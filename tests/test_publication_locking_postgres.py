"""Real PostgreSQL lock tests for filesystem work outside publication transactions."""
import asyncio
from copy import deepcopy
import threading

import pytest
from sqlalchemy import select, text

from tests.test_inference_completion_postgres import pg
from zevo.db import Run
from zevo.api.routers.shared.tickets import _lock_run_for_ticket_creation
from zevo.engine.run import remeasurement as rm, measurement_storage as ms
from zevo.engine.method import evaluation_identity
from fastapi import HTTPException


@pytest.mark.asyncio
async def test_ticket_creation_reports_retryable_busy_without_aborting_session(pg):
    async with pg() as seed:
        seed.add(Run(id='busy', status='running', metric='accuracy'))
        await seed.commit()
    async with pg() as holder, pg() as caller:
        await holder.scalar(select(Run).where(Run.id == 'busy').with_for_update())
        with pytest.raises(HTTPException) as error:
            await asyncio.wait_for(_lock_run_for_ticket_creation(caller, 'busy'), 2)
        assert error.value.status_code == 503
        assert error.value.detail['error'] == 'run_busy'
        assert error.value.headers['Retry-After'] == '5'
        assert await caller.scalar(text('SELECT 1')) == 1
        await holder.rollback()
        run = await _lock_run_for_ticket_creation(caller, 'busy')
        assert run.id == 'busy'
        await caller.rollback()


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel', [False, True])
async def test_hashing_does_not_hold_run_lock_and_publication_rechecks_run(pg, tmp_path, monkeypatch, cancel):
    monkeypatch.setattr(ms, 'work_dir_root', lambda: str(tmp_path / 'runs'))
    contract = {'version': 1, 'members': []}
    async with pg() as seed:
        run = Run(id='publish', status='running', metric='accuracy', holdout={
            'test_sets': [{'name': 'math', 'metric': 'accuracy'}], 'evaluation_contract': contract})
        seed.add(run)
        rm._store(run, {'id': 'revision', 'lane': 'held_out_test', 'status': 'running',
                        'base_model': 'model', 'cohort': []})
        await seed.commit()
    entered, release = threading.Event(), threading.Event()
    calls = []
    def snapshot(suite):
        calls.append(suite)
        entered.set()
        assert release.wait(10)
        return contract
    monkeypatch.setattr(evaluation_identity, 'snapshot_test_contract', snapshot)
    async with pg() as publisher:
        run = await publisher.get(Run, 'publish')
        task = asyncio.create_task(rm._publish(publisher, run, deepcopy(rm.pending(run))))
        try:
            for _ in range(200):
                if entered.is_set():
                    break
                await asyncio.sleep(.01)
            assert entered.is_set()
            async with pg() as other:
                current = await asyncio.wait_for(_lock_run_for_ticket_creation(other, 'publish'), 2)
                if cancel:
                    current.status = 'cancelled'
                else:
                    current.lifecycle = {**current.lifecycle, 'checkpoint_child': 'child'}
                await other.commit()
        finally:
            release.set()
        if cancel:
            with pytest.raises(rm.StaleMeasurementBatch):
                await task
            await publisher.rollback()
        else:
            await task
            assert run.lifecycle['checkpoint_child'] == 'child'
            assert rm.batches(run)[0]['status'] == 'published'
    assert len(calls) == 1
