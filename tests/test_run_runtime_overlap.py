from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db.models import Base, InfraInstance, Run
from zevo.engine.observe.runtime import queue_timing
from zevo.engine.observe.dashboard import aggregate_runs
from zevo.engine.cost.budget import snapshot_for_run
from zevo.api.routers.shared.runs import _queue_wait_state_for_runs


START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def at(hours):
    return START + timedelta(hours=hours)


def resource(created, ready=None, released=None, stage_start=None, stage_exit=None,
             state="PENDING", provider="cluster"):
    return SimpleNamespace(
        provider=provider, created_at=at(created),
        ready_at=at(ready) if ready is not None else None,
        released_at=at(released) if released is not None else None,
        meta={"stage_started_at": at(stage_start).isoformat() if stage_start is not None else None,
              "scheduler_event_exit_at": at(stage_exit).isoformat() if stage_exit is not None else None,
              "scheduler_state": state},
    )


def test_parallel_wait_does_not_freeze_running_work():
    rows = [resource(0), resource(0, 1, stage_start=1, state="RUNNING")]
    result = queue_timing(START, None, rows, now=at(4))
    assert result.queue_seconds == 4 * 3600
    assert result.excluded_seconds == 3600
    assert not result.waiting_only


def test_parallel_execution_counts_once_and_stops_when_work_finishes():
    rows = [resource(0), resource(0, 1, stage_start=1, stage_exit=3, state="COMPLETED"),
            resource(1, 2, stage_start=2, stage_exit=4, state="COMPLETED")]
    result = queue_timing(START, None, rows + rows, now=at(5))
    assert result.queue_seconds == 5 * 3600
    assert result.excluded_seconds == 2 * 3600
    assert result.waiting_only


def test_two_pending_jobs_freeze_once():
    result = queue_timing(START, None, [resource(0), resource(1)], now=at(4))
    assert result.excluded_seconds == 4 * 3600
    assert result.waiting_only


def test_idle_retained_allocation_is_not_execution():
    rows = [resource(1), resource(0, 0, state="COMPLETED")]
    result = queue_timing(START, None, rows, now=at(4))
    assert result.excluded_seconds == 3 * 3600
    assert result.waiting_only


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "OUT_OF_MEMORY", "CANCELLED", "TIMEOUT"])
@pytest.mark.parametrize("retained", [False, True])
def test_missing_exit_event_preserves_runtime_after_terminal_poll(state, retained):
    work = resource(0, 1, stage_start=1, state="RUNNING")
    rows = [resource(0), work]
    before = queue_timing(START, None, rows, now=at(4))
    work.meta.update(scheduler_state=state, workload_terminal_observed_at=at(4).isoformat(),
                     monitor_last_at=at(6).isoformat())
    work.released_at = None if retained else at(5)
    after = queue_timing(START, None, rows, now=at(6))
    assert 4 * 3600 - before.excluded_seconds == 6 * 3600 - after.excluded_seconds
    assert after.waiting_only


def test_legacy_terminal_poll_bounds_execution_not_retained_allocation_lifetime():
    work = resource(0, 1, released=9, stage_start=1, state="COMPLETED")
    work.meta['monitor_last_at'] = at(4).isoformat()
    result = queue_timing(START, None, [resource(0), work], now=at(10))
    assert result.excluded_seconds == 7 * 3600


def test_exact_exit_takes_precedence_over_poll_and_release():
    work = resource(0, 1, released=8, stage_start=1, stage_exit=3, state="COMPLETED")
    work.meta['workload_terminal_observed_at'] = at(4).isoformat()
    assert queue_timing(START, None, [resource(0), work], now=at(10)).excluded_seconds == 8 * 3600


@pytest.mark.parametrize("state", ["COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"])
def test_late_terminal_backfill_does_not_extend_released_workload(state):
    work = resource(0, 1, released=4, stage_start=1, state=state)
    work.meta.update(workload_terminal_observed_at=at(100).isoformat(),
                     monitor_last_at=at(100).isoformat())
    result = queue_timing(START, None, [resource(0), work], now=at(101))
    assert result.excluded_seconds == 98 * 3600
    assert result.waiting_only


def test_legacy_job_release_preserves_known_running_period():
    work = resource(0, 1, released=4, stage_start=1, state="COMPLETED")
    assert queue_timing(START, None, [resource(0), work], now=at(5)).excluded_seconds == 2 * 3600


@pytest.mark.parametrize("mode,excluded", [("per_submission", 2), ("per_run", 5)])
def test_ready_time_fallback_is_not_an_idle_allocation(mode, excluded):
    work = resource(0, 1, released=4, state="COMPLETED")
    work.meta['gpu_allocation_mode'] = mode
    assert queue_timing(START, None, [resource(0), work], now=at(5)).excluded_seconds == excluded * 3600


def test_bounds_and_malformed_metadata():
    rows = [resource(-2), resource(-3, -2, stage_start=-2, stage_exit=10, state="COMPLETED")]
    result = queue_timing(START, at(4), rows, now=at(8))
    assert result.queue_seconds == 4 * 3600
    assert result.excluded_seconds == 0
    assert not result.waiting_only
    rows[1].meta['stage_started_at'] = 'invalid'
    assert queue_timing(START, at(4), rows, now=at(8)).excluded_seconds == 4 * 3600


@pytest.mark.asyncio
@pytest.mark.parametrize("end_source", ["exit", "poll", "legacy_poll", "late_poll"])
async def test_api_dashboard_and_budget_agree_on_historical_overlap(end_source):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        run = Run(id="parallel", metric="accuracy", status="success", started_at=START, finished_at=at(5),
                  max_runtime_hours=2.5, max_queue_wait_hours=10)
        db.add(run)
        for i, row in enumerate([
            resource(0, released=5),
            resource(0, 1, released=5, stage_start=1, stage_exit=4, state="COMPLETED"),
        ]):
            if i == 1 and end_source != "exit":
                row.meta.pop("scheduler_event_exit_at")
                row.meta["workload_terminal_observed_at" if end_source == "poll" else "monitor_last_at"] = at(4).isoformat()
                if end_source == "late_poll":
                    row.released_at = at(4)
                    row.meta["workload_terminal_observed_at"] = at(100).isoformat()
            db.add(InfraInstance(id=str(i), run_id=run.id, **vars(row)))
        await db.commit()
        excluded, waiting = await _queue_wait_state_for_runs(db, [run])
        assert excluded == {run.id: 2 * 3600}
        assert not waiting
        stats = await aggregate_runs(db, select(Run), _queue_wait_state_for_runs)
        assert stats['runtime_seconds']['all'] == 3 * 3600
        budget = await snapshot_for_run(db, run.id)
        assert budget.elapsed_runtime_hours == 3
        assert budget.over_time_limit
        # Queue-wait policy retains its independent acquisition-latency limit.
        assert budget.queue_wait_hours == 5
    await engine.dispose()


@pytest.mark.asyncio
async def test_api_live_parallel_work_unfreezes_timer():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    now = datetime.now(timezone.utc)
    async with async_sessionmaker(engine, expire_on_commit=False)() as db:
        run = Run(id="live", metric="accuracy", started_at=now-timedelta(hours=4))
        db.add(run)
        db.add_all([
            InfraInstance(id="waiting", run_id=run.id, provider="cluster", created_at=run.started_at),
            InfraInstance(id="running", run_id=run.id, provider="cluster", created_at=run.started_at,
                          ready_at=now-timedelta(hours=3),
                          meta={"scheduler_state": "RUNNING", "stage_started_at": (now-timedelta(hours=3)).isoformat()}),
        ])
        await db.commit()
        excluded, waiting = await _queue_wait_state_for_runs(db, [run])
        assert excluded[run.id] == 3600
        assert not waiting
        assert (await snapshot_for_run(db, run.id)).elapsed_runtime_hours == pytest.approx(3, abs=.01)
    await engine.dispose()
