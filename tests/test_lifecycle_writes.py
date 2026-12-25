from copy import deepcopy

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db import Base, Run, Ticket
from zevo.db.lifecycle_writes import LifecycleConflict
from zevo.engine.run import remeasurement as rm, measurement_storage as ms


@pytest_asyncio.fixture
async def sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "work_dir_root", lambda: str(tmp_path / "runs"))
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/state.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as s:
        r = Run(id="r", status="running", metric="accuracy", lifecycle={
            "adaptive_checkpoints": {"k": {"inference_ticket_id": "", "resume_queued": False}},
            "other": "keep"})
        s.add(r)
        rm._store(r, {"id": "revision", "status": "running", "lane": "held_out_test", "cohort": []})
        await s.commit()
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_remeasurement_after_commit_preserves_concurrent_checkpoint(sessions):
    async with sessions() as heldout:
        old = await heldout.get(Run, "r")
        batch = deepcopy(rm.batches(old)[0])
        rm._store(old, batch)
        await heldout.commit()  # The original row lock no longer protects old.
        async with sessions() as api:
            current = await api.get(Run, "r")
            current.lifecycle = {**current.lifecycle, "adaptive_checkpoints": {
                "k": {"inference_ticket_id": "infer", "resume_queued": False}}}
            api.add(Ticket(id="infer", run_id="r", agent_id="inference"))
            await api.commit()
        rm._store(old, batch)
        await heldout.commit()
        assert old.lifecycle["adaptive_checkpoints"]["k"]["inference_ticket_id"] == "infer"
    async with sessions() as reader:
        current = await reader.get(Run, "r")
        assert current.lifecycle["adaptive_checkpoints"]["k"]["inference_ticket_id"] == "infer"
        assert current.lifecycle["token_budget_remeasurements"][0]["storage_version"] == 3


@pytest.mark.asyncio
async def test_stale_checkpoint_writer_preserves_new_measurement_progress(sessions):
    async with sessions() as checkpoint:
        stale = await checkpoint.get(Run, "r")
        async with sessions() as heldout:
            current = await heldout.get(Run, "r")
            batch = deepcopy(rm.batches(current)[0])
            batch["status"] = "published"
            rm._store(current, batch)
            await heldout.commit()
        stale.lifecycle = {**stale.lifecycle, "adaptive_checkpoints": {
            "k": {"inference_ticket_id": "infer", "resume_queued": False}}}
        await checkpoint.commit()
        assert stale.lifecycle["token_budget_remeasurements"][0]["status"] == "published"


@pytest.mark.asyncio
@pytest.mark.parametrize("same_value", [False, True])
async def test_same_path_conflict_is_not_silently_overwritten(sessions, same_value):
    async with sessions() as a, sessions() as b:
        first, second = await a.get(Run, "r"), await b.get(Run, "r")
        first.lifecycle = {**first.lifecycle, "other": "new"}
        await a.commit()
        second.lifecycle = {**second.lifecycle, "other": "new" if same_value else "different"}
        if same_value:
            await b.commit()
        else:
            with pytest.raises(LifecycleConflict, match="other"):
                await b.commit()
            await b.rollback()
        await b.refresh(second)
        assert second.lifecycle["other"] == "new"


@pytest.mark.asyncio
async def test_disjoint_nested_changes_and_deletion_preserve_other_writer(sessions):
    async with sessions() as a, sessions() as b:
        first, second = await a.get(Run, "r"), await b.get(Run, "r")
        first.lifecycle = deepcopy(first.lifecycle)
        first.lifecycle["adaptive_checkpoints"]["k"]["inference_ticket_id"] = "infer"
        await a.commit()
        body = deepcopy(second.lifecycle)
        body["adaptive_checkpoints"]["k"]["resume_queued"] = True
        del body["other"]
        second.lifecycle = body
        await b.commit()
        assert second.lifecycle["adaptive_checkpoints"]["k"] == {"inference_ticket_id": "infer", "resume_queued": True}
        assert "other" not in second.lifecycle
        # A second flush must use the merged baseline rather than the old one.
        second.lifecycle = {**second.lifecycle, "added": True}
        await b.commit()
        assert second.lifecycle["adaptive_checkpoints"]["k"]["inference_ticket_id"] == "infer"


@pytest.mark.asyncio
async def test_stale_batch_version_cannot_overwrite_newer_committed_revision(sessions):
    async with sessions() as a, sessions() as b:
        first, second = await a.get(Run, "r"), await b.get(Run, "r")
        batch = deepcopy(rm.batches(first)[0])
        stale = deepcopy(rm.batches(second)[0])
        batch["status"] = "published"
        rm._store(first, batch)
        await a.commit()
        stale["status"] = "paused"
        rm._store(second, stale)
        with pytest.raises(LifecycleConflict, match="token_budget_remeasurements"):
            await b.commit()
        await b.rollback()
        await b.refresh(second)
        assert rm.batches(second)[0]["status"] == "published"


@pytest.mark.asyncio
async def test_summary_query_does_not_load_deferred_lifecycle(sessions):
    from sqlalchemy import select, inspect
    from sqlalchemy.orm import load_only
    async with sessions() as s:
        run = await s.scalar(select(Run).options(load_only(Run.id, Run.status, raiseload=True)))
        assert 'lifecycle' in inspect(run).unloaded
        run.status = 'awaiting_input'
        await s.commit()
        assert 'lifecycle' in inspect(run).unloaded
        await s.refresh(run, ['lifecycle'])
        run.lifecycle = {**run.lifecycle, 'other': 'updated'}
        await s.commit()
        assert run.lifecycle['other'] == 'updated'
