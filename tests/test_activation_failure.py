from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db import Base, Run, Ticket, HeartbeatRun, AgentWakeupRequest, HeartbeatResult
from sqlalchemy import select
from zevo.engine.run.activation_failure import ACTIVATION_KEY, track_activation_failures, persist_activation_failure


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['running', 'cancelled', 'newer', 'finished', 'before_activation'])
async def test_unhandled_failure_only_closes_its_own_active_heartbeat(tmp_path, mode):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path}/failure.db')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    now = datetime.now(timezone.utc)
    async with factory() as db:
        db.add_all([Run(id='run', metric='accuracy'),
            Ticket(id='ticket', run_id='run', agent_id='inference', status='cancelled' if mode=='cancelled' else 'running'),
            HeartbeatRun(id='old', ticket_id='ticket', agent_id='inference', driver='test', model='test',
                         started_at=now, finished_at=now if mode=='finished' else None)])
        if mode=='newer':
            db.add(HeartbeatRun(id='new', ticket_id='ticket', agent_id='inference', driver='test', model='test', started_at=now+timedelta(seconds=1)))
        await db.commit()
    @track_activation_failures
    async def broken(session):
        if mode!='before_activation':session.info[ACTIVATION_KEY]=('ticket','old')
        raise RuntimeError('result registration failed')
    async with factory() as db:
        # A stale identity from another invocation must never be reused.
        db.info[ACTIVATION_KEY]=('ticket','old')
        with pytest.raises(RuntimeError, match='result registration failed'):
            await broken(db)
        assert ACTIVATION_KEY not in db.info
    async with factory() as db:
        hb=await db.get(HeartbeatRun,'old');t=await db.get(Ticket,'ticket')
        if mode in ['running','cancelled','newer']:
            assert hb.finished_at and 'result registration failed' in hb.error_message
        else:assert not hb.error_message
        assert t.status == ('repairing' if mode=='running' else 'cancelled' if mode=='cancelled' else 'running')
        if mode == 'running':
            assert t.repair_attempts == 1 and t.repair_route == 'self'
            wake = (await db.scalars(select(AgentWakeupRequest))).one()
            assert wake.ticket_id == t.id and wake.source == 'retry'
            result = (await db.scalars(select(HeartbeatResult))).one()
            assert result.heartbeat_id == 'old' and result.status == 'failed'
    await engine.dispose()


@pytest.mark.asyncio
async def test_failure_persistence_waits_for_database_recovery(monkeypatch):
    from unittest.mock import AsyncMock
    from sqlalchemy.exc import DBAPIError
    import zevo.engine.run.activation_failure as failure
    database_down = DBAPIError("", {}, RuntimeError("database system is in recovery mode"))
    persist = AsyncMock(side_effect=[database_down, database_down, None])
    sleep = AsyncMock()
    monkeypatch.setattr(failure, "persist_activation_failure", persist)
    monkeypatch.setattr(failure.asyncio, "sleep", sleep)
    await failure.persist_failure_with_retry(None, ("t", "h"), RuntimeError("registration interrupted"))
    assert persist.await_count == 3
    assert [call.args[0] for call in sleep.await_args_list] == [2, 5]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["complete", "failed", "superseded", "limit", "cancelled"])
async def test_completed_collect_recovers_without_resubmission(tmp_path, mode):
    from zevo.db import InfraInstance
    from zevo.engine.run.repair_progress import collect_repair_authorized, execution_retry_authorized
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/collect.db")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        db.add_all([
            Run(id="run", metric="accuracy", status="cancelled" if mode == "cancelled" else "running"),
            Ticket(id="ticket", run_id="run", agent_id="train", lane="optimization", status="running"),
            HeartbeatRun(id="hb", ticket_id="ticket", agent_id="train", driver="test", model="test",
                         activation_phase="collect"),
            InfraInstance(id="job", run_id="run", ticket_id="ticket", provider="cluster", instance_id="250409",
                meta={"resource_request": True, "execution_attempt": 6,
                      "scheduler_state": "FAILED" if mode == "failed" else "COMPLETED",
                      "superseded_by_instruction_id": "instruction" if mode == "superseded" else "",
                      "collection_recoveries": 3 if mode == "limit" else 0}),
        ])
        await db.commit()
    await persist_activation_failure(factory, ("ticket", "hb"), RuntimeError("database disconnected"))
    await persist_activation_failure(factory, ("ticket", "hb"), RuntimeError("database disconnected"))
    async with factory() as db:
        job = await db.get(InfraInstance, "job")
        ticket = await db.get(Ticket, "ticket")
        assert collect_repair_authorized(job.meta) == (mode == "complete")
        assert not execution_retry_authorized(job.meta)
        if mode == "complete":
            assert ticket.status == "repairing" and ticket.repair_attempts == 1
            assert job.meta["execution_attempt"] == 6 and job.meta["collection_recoveries"] == 1
            wakes = (await db.scalars(select(AgentWakeupRequest))).all()
            assert len(wakes) == 1
        assert (await db.get(HeartbeatRun, "hb")).finished_at is not None
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize('agent,driver,lane,attempts,run_status,expected_route,retry', [
    ('data', 'test', 'optimization', 19, 'running', 'self', True),
    ('data', 'test', 'optimization', 20, 'running', 'orchestrator', False),
    ('orchestrator', 'test', 'optimization', 20, 'running', 'terminal', False),
    ('evaluation', 'evaluation_runner', 'optimization', 3, 'running', 'orchestrator', False),
    ('evaluation', 'evaluation_runner', 'held_out_test', 3, 'running', 'terminal', False),
    ('data', 'test', 'optimization', 3, 'cancelled', 'terminal', False),
])
async def test_runner_failure_preserves_limits_and_does_not_queue_duplicate_repairs(
    tmp_path, agent, driver, lane, attempts, run_status, expected_route, retry,
):
    engine = create_async_engine(f'sqlite+aiosqlite:///{tmp_path}/bounded.db')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        db.add_all([
            Run(id='run', metric='accuracy', status=run_status),
            Ticket(id='ticket', run_id='run', agent_id=agent, lane=lane,
                   status='running', repair_attempts=attempts),
            HeartbeatRun(id='hb', ticket_id='ticket', agent_id=agent,
                         driver=driver, model='test'),
        ])
        await db.commit()
    for _ in range(2):
        await persist_activation_failure(factory, ('ticket', 'hb'), RuntimeError('result registration failed'))
    async with factory() as db:
        ticket = await db.get(Ticket, 'ticket')
        assert ticket.status == ('repairing' if retry else 'failed')
        assert ticket.repair_attempts == attempts + int(retry)
        assert ticket.repair_route == expected_route
        wakes = (await db.scalars(select(AgentWakeupRequest))).all()
        assert len(wakes) == int(retry)
        if retry:
            assert wakes[0].payload['repair_attempt'] == 20
        results = (await db.scalars(select(HeartbeatResult))).all()
        assert len(results) == (0 if run_status == 'cancelled' else 1)
    await engine.dispose()
