"""A long run is not a dead run.

The stuck-ticket sweep used `heartbeat.started_at` to decide whether the runner
had crashed. That timestamp never changes, so the test really asked "has this
been going a while?" — and answered yes for every training job that outlived the
cutoff, failing healthy tickets on a timer while the GPU was still working. The
three longest training activations in this system ran 2932s, 2353s and 2054s
against a 1800s cutoff; at the moment the old rule fired, all three had been
silent for under twenty seconds.

Liveness now comes from the transcript, which an agent writes continuously for
as long as it is working.
"""

import datetime as dt
import json

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db.models import (
    AgentWakeupRequest, Base, ExecutionEvent, HeartbeatResult, HeartbeatRun, InfraInstance, Run,
    RunInstruction, Ticket, TicketMessage, TranscriptEvent, WorkProduct,
)
from zevo.api.routers.shared.runs import _finish_run_heartbeats
from zevo.engine.run.scheduler.reconciler import (
    _close_stale_terminal_heartbeats,
    _next_slurm_poll_interval,
    _parse_slurm_status_event,
    _persist_slurm_execution_marker,
    _record_slurm_status_event,
    _reconcile_slurm_stage_jobs,
    _release_run_instances,
    _slurm_telemetry_path,
    _sweep_stuck_tickets,
)

CUTOFF = 1800


@pytest.mark.parametrize("value", [None, "invalid", 0, -1, float("nan"), float("inf"), 1e30])
def test_invalid_marker_time_falls_back_to_receive_time(value):
    from zevo.engine.run.scheduler.reconciler import _marker_datetime

    before = dt.datetime.now(dt.timezone.utc)
    actual = _marker_datetime(value)
    assert before <= actual <= dt.datetime.now(dt.timezone.utc)


def test_marker_time_rejects_implausible_future_clock():
    from zevo.engine.run.scheduler.reconciler import _marker_datetime

    before = dt.datetime.now(dt.timezone.utc)
    actual = _marker_datetime((before + dt.timedelta(days=2)).timestamp())
    assert before <= actual <= dt.datetime.now(dt.timezone.utc)


def test_slurm_status_event_parser_accepts_only_the_exact_job() -> None:
    running = _parse_slurm_status_event(
        "ZEVO_SLURM_EVENT_V1|12345|RUNNING||2026-09-03T04:29:00Z",
        expected_job_id="12345",
    )
    assert running is not None
    assert running[0] == "RUNNING"
    assert running[1] is None
    assert running[2].tzinfo is not None

    exited = _parse_slurm_status_event(
        "ZEVO_SLURM_EVENT_V1|12345|EXITED|7|2026-09-03T04:30:00Z",
        expected_job_id="12345",
    )
    assert exited is not None
    assert exited[:2] == ("EXITED", 7)
    assert _parse_slurm_status_event(
        "ZEVO_SLURM_EVENT_V1|99999|RUNNING||2026-09-03T04:29:00Z",
        expected_job_id="12345",
    ) is None


def test_slurm_poll_interval_resets_queue_backoff_when_job_starts() -> None:
    assert _next_slurm_poll_interval(
        previous_state="PENDING", state="RUNNING", agent_id="inference",
        previous_interval=300,
    ) == 30
    assert _next_slurm_poll_interval(
        previous_state="PENDING", state="RUNNING", agent_id="train",
        previous_interval=300,
    ) == 60


def test_slurm_pending_backoff_is_stage_aware() -> None:
    assert _next_slurm_poll_interval(
        previous_state="PENDING", state="PENDING", agent_id="inference",
        previous_interval=120,
    ) == 120
    assert _next_slurm_poll_interval(
        previous_state="PENDING", state="PENDING", agent_id="train",
        previous_interval=240,
    ) == 300
    assert _next_slurm_poll_interval(
        previous_state="PENDING", state="PENDING", agent_id="inference",
        previous_interval=None,
    ) == 30


def test_slurm_telemetry_path_must_stay_inside_ticket_workspace() -> None:
    root = "/remote/run/train-001"
    assert _slurm_telemetry_path({
        "remote_workdir": root,
        "log_path": root + "/slurm-123.out",
    }) == root + "/slurm-123.out"
    assert _slurm_telemetry_path({
        "remote_workdir": root,
        "log_path": root + "/../secret",
    }) == ""
    assert _slurm_telemetry_path({
        "remote_workdir": root,
        "log_path": "/etc/passwd",
    }) == ""


def _ago(seconds: float) -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=seconds)


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as s:
        s.add(Run(metric="accuracy", id="r1", agent_objective="liveness", status="running"))
        await s.commit()
        yield s
    await engine.dispose()


async def _mk(session, ticket_id, *, started_ago, chatter_ago=None, finished=False):
    """One in-progress ticket with a live heartbeat, optionally still talking."""
    session.add(Ticket(id=ticket_id, run_id="r1", agent_id="train",
                       status="running", payload={}))
    hb = HeartbeatRun(
        id=f"hb-{ticket_id}", ticket_id=ticket_id, agent_id="train",
        driver="claude_cli", model="m", started_at=_ago(started_ago),
        finished_at=_ago(0) if finished else None,
        exit_code=0 if finished else -1, stdout_path="", stderr_path="",
        error_message="",
    )
    session.add(hb)
    if chatter_ago is not None:
        session.add(TranscriptEvent(
            heartbeat_id=hb.id, seq=1, type="tool_call", payload={},
            ts=_ago(chatter_ago),
        ))
    await session.commit()


@pytest.mark.asyncio
async def test_remote_training_markers_restore_and_merge_live_chart_rows(session):
    ticket_id = "train-telemetry-001"
    heartbeat = HeartbeatRun(
        id="hb-train-telemetry", ticket_id=ticket_id, agent_id="train",
        driver="claude_cli", model="m", activation_phase="submit",
        stdout_path="", stderr_path="", error_message="",
    )
    session.add_all([
        Ticket(
            id=ticket_id, run_id="r1", agent_id="train",
            status="running", payload={},
        ),
        heartbeat,
    ])
    await session.commit()
    emitted = dt.datetime.now(dt.timezone.utc).timestamp()
    attempt_id = "550e8400-e29b-41d4-a716-446655440000"

    await _persist_slurm_execution_marker(
        session, ticket_id=ticket_id, heartbeat=heartbeat, kind="attempt",
        payload={"attempt_id": attempt_id, "t": emitted}, phase="train",
        attempt_id=attempt_id,
    )
    await _persist_slurm_execution_marker(
        session, ticket_id=ticket_id, heartbeat=heartbeat, kind="progress",
        payload={
            "attempt_id": attempt_id, "step": 20, "total": 100,
            "loss": 1.2, "learning_rate": 2e-5, "t": emitted,
        },
        phase="train", attempt_id=attempt_id,
    )
    # Trainer emits evaluation separately at the same step. It enriches the
    # chart row instead of erasing its training loss or creating a duplicate.
    await _persist_slurm_execution_marker(
        session, ticket_id=ticket_id, heartbeat=heartbeat, kind="progress",
        payload={
            "attempt_id": attempt_id, "step": 20, "total": 100,
            "eval_loss": 0.8, "eval_mean_token_accuracy": 0.7,
            "t": emitted + 1,
        },
        phase="train", attempt_id=attempt_id,
    )
    # Reconnecting `tail -n +1` replays the log; persistence remains idempotent.
    await _persist_slurm_execution_marker(
        session, ticket_id=ticket_id, heartbeat=heartbeat, kind="progress",
        payload={
            "attempt_id": attempt_id, "step": 20, "total": 100,
            "loss": 1.2, "learning_rate": 2e-5, "t": emitted,
        },
        phase="train", attempt_id=attempt_id,
    )
    await session.commit()

    rows = (await session.execute(
        select(ExecutionEvent).where(ExecutionEvent.ticket_id == ticket_id)
    )).scalars().all()
    attempts = [row for row in rows if row.event_type == "attempt"]
    progress = [row for row in rows if row.event_type == "progress"]
    assert len(attempts) == 1
    assert len(progress) == 1
    assert progress[0].loss == pytest.approx(1.2)
    assert progress[0].extras["loss"] == pytest.approx(1.2)
    assert progress[0].extras["eval_loss"] == pytest.approx(0.8)
    assert progress[0].extras["eval_mean_token_accuracy"] == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_multiday_log_replay_preserves_phase_clock_and_progress_order(session, monkeypatch):
    from zevo.engine.run.scheduler import reconciler

    started = dt.datetime(2026, 11, 25, 17, 0, tzinfo=dt.timezone.utc)

    class Clock(dt.datetime):
        current = started

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz)

    monkeypatch.setattr(reconciler, "datetime", Clock)
    await _mk(session, "train-multiday", started_ago=0)
    heartbeat = await session.get(HeartbeatRun, "hb-train-multiday")
    markers = [
        ("phase", "setup", 0, started),
        ("phase", "train", 0, started + dt.timedelta(minutes=3)),
        ("progress", "train", 20, started + dt.timedelta(hours=2)),
        ("progress", "train", 40, started + dt.timedelta(hours=4)),
        ("progress", "train", 380, started + dt.timedelta(hours=29)),
    ]

    async def persist(marker):
        kind, phase, step, emitted = marker
        await _persist_slurm_execution_marker(
            session, ticket_id=heartbeat.ticket_id, heartbeat=heartbeat,
            kind=kind, phase=phase, attempt_id="same-training-process",
            payload={"t": emitted.timestamp(), "step": step, "total": 500,
                     "loss": -0.002},
        )
        await session.commit()

    # Receive live events, then replay the same log after a scheduler reconnect.
    for marker in markers:
        Clock.current = marker[3]
        await persist(marker)
    for days in (2, 7):
        Clock.current = started + dt.timedelta(days=days)
        for marker in markers:
            await persist(marker)

        rows = (await session.scalars(select(ExecutionEvent).where(
            ExecutionEvent.ticket_id == heartbeat.ticket_id,
        ).order_by(ExecutionEvent.ts))).all()
        assert len(rows) == len(markers)  # no duplicate phase starts
        assert [(row.event_type, row.phase, row.current_step,
                 row.ts.replace(tzinfo=dt.timezone.utc)) for row in rows] == markers


@pytest.mark.asyncio
async def test_a_long_run_that_is_still_talking_survives(session):
    # The regression: 49 minutes in, well past the cutoff, but it spoke 3s ago.
    await _mk(session, "train-009", started_ago=2932, chatter_ago=3)
    swept = await _sweep_stuck_tickets(session, CUTOFF)
    assert swept == 0
    tk = await session.get(Ticket, "train-009")
    assert tk.status == "running"


@pytest.mark.asyncio
async def test_a_run_that_went_quiet_is_still_swept(session):
    # The case the sweep exists for: the heartbeat is open and nothing has come
    # out of it for longer than the cutoff.
    await _mk(session, "train-030", started_ago=4000, chatter_ago=2400)
    swept = await _sweep_stuck_tickets(session, CUTOFF)
    assert swept == 1
    tk = await session.get(Ticket, "train-030")
    assert tk.status == "failed"
    assert "silent for" in tk.error_message


@pytest.mark.asyncio
async def test_instruction_paused_activation_is_not_swept_as_dead(session):
    await _mk(session, "train-paused", started_ago=4000, chatter_ago=2400)
    session.add(RunInstruction(
        id="instruction-pausing-run", run_id="r1", body="Change the plan",
        status="delivered", agent_response="",
    ))
    await session.commit()

    assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    assert (await session.get(Ticket, "train-paused")).status == "running"


@pytest.mark.asyncio
async def test_an_activation_that_never_spoke_falls_back_to_its_start(session):
    # No transcript at all — the one case `started_at` was always right about.
    await _mk(session, "train-031", started_ago=4000, chatter_ago=None)
    assert await _sweep_stuck_tickets(session, CUTOFF) == 1
    assert (await session.get(Ticket, "train-031")).status == "failed"


@pytest.mark.asyncio
async def test_a_young_silent_activation_is_left_alone(session):
    # Startup is quiet — model load, ssh, dataset download — and that is normal
    # for a while. Only quiet PAST the cutoff is a symptom.
    await _mk(session, "train-032", started_ago=600, chatter_ago=None)
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0


@pytest.mark.asyncio
async def test_a_finished_heartbeat_still_sweeps_its_ticket(session):
    # Unchanged path: the runner closed the heartbeat but the ticket was left
    # running, which is a real crash-after-close.
    await _mk(session, "train-033", started_ago=100, chatter_ago=10, finished=True)
    assert await _sweep_stuck_tickets(session, CUTOFF) == 1
    assert (await session.get(Ticket, "train-033")).status == "failed"


@pytest.mark.asyncio
async def test_the_sweep_stays_idempotent(session):
    await _mk(session, "train-034", started_ago=4000, chatter_ago=3900)
    assert await _sweep_stuck_tickets(session, CUTOFF) == 1
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0


@pytest.mark.asyncio
async def test_stale_heartbeat_on_terminal_run_is_closed(session):
    await _mk(session, "train-terminal", started_ago=4000, chatter_ago=3900)
    run = await session.get(Run, "r1")
    run.status = "cancelled"
    await session.commit()

    assert await _close_stale_terminal_heartbeats(session, CUTOFF) == 1
    heartbeat = await session.get(HeartbeatRun, "hb-train-terminal")
    assert heartbeat.finished_at is not None
    assert heartbeat.exit_code == 130
    assert await _close_stale_terminal_heartbeats(session, CUTOFF) == 0


@pytest.mark.asyncio
async def test_cancel_path_closes_open_heartbeat_immediately(session):
    await _mk(session, "train-cancelled", started_ago=60, chatter_ago=1)

    assert await _finish_run_heartbeats(
        session,
        "r1",
        reason="cancelled by user (run cancelled)",
    ) == 1
    await session.commit()

    heartbeat = await session.get(HeartbeatRun, "hb-train-cancelled")
    assert heartbeat.finished_at is not None
    assert heartbeat.exit_code == 130


@pytest.mark.asyncio
async def test_fresh_heartbeat_on_terminal_run_gets_a_grace_period(session):
    await _mk(session, "train-finishing", started_ago=60, chatter_ago=2)
    run = await session.get(Run, "r1")
    run.status = "success"
    await session.commit()

    assert await _close_stale_terminal_heartbeats(session, CUTOFF) == 0
    heartbeat = await session.get(HeartbeatRun, "hb-train-finishing")
    assert heartbeat.finished_at is None


@pytest.mark.asyncio
async def test_normal_finalization_honors_explicit_manual_release(session, tmp_path):
    """auto_release=false is an intentional lifecycle choice, not a hint that
    reconciliation may silently ignore."""
    path = tmp_path / "device_info.json"
    path.write_text(json.dumps({
        "provider": "cloud", "cloud_backend": "vastai",
        "instance_id": "cloud-manual-1", "auto_release": False,
        "ssh": {"host": "gpu.example", "port": 22, "user": "root", "key_path": "/tmp/key"},
        "gpu": {"has_gpu": True, "gpu_count": 1},
    }), encoding="utf-8")
    session.add(Ticket(
        id="infra-manual", run_id="r1", agent_id="infrastructure",
        status="succeeded", payload={}
    ))
    session.add(WorkProduct(
        ticket_id="infra-manual", role="device_info", path=str(path), meta={},
    ))
    row = InfraInstance(
        instance_id="cloud-manual-1", provider="cloud", status="ready",
        run_id="r1", ticket_id="infra-manual", dph=0.1,
        meta={"backend": "vastai", "auto_release": False},
    )
    session.add(row)
    await session.commit()

    run = await session.get(Run, "r1")
    assert await _release_run_instances(session, run) == 0
    await session.refresh(row)
    assert row.status == "ready"
    assert row.released_at is None


@pytest.mark.asyncio
@pytest.mark.parametrize("historical", [False, True])
async def test_slurm_watcher_wakes_deferred_ticket_only_at_terminal(
    session, monkeypatch, historical,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="train-slurm-001", run_id="r1", agent_id="train",
        status="waiting_external", payload={}, inputs={},
    )
    job = InfraInstance(
        instance_id="12345", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "PENDING",
            "submission_committed": True,
        },
    )
    if historical:
        job.released_at = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=10)
        job.meta["workload_terminal_observed_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
    session.add_all([ticket, job])
    await session.commit()

    async def connection(*_args, **_kwargs):
        return {"host": "cluster", "port": 22, "user": "u"}

    async def completed(*_args, **_kwargs):
        return "COMPLETED", "0:0", "None", None

    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", completed)

    checked, resumed = await _reconcile_slurm_stage_jobs(session)
    assert (checked, resumed) == (1, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert job.status == "released"
    assert job.ready_at == job.created_at
    assert job.meta["workload_terminal_observed_at"]
    if historical:
        assert reconciler._meta_datetime(job.meta["workload_terminal_observed_at"]) == reconciler._aware(job.released_at)
    wakeups = (await session.execute(
        select(AgentWakeupRequest).where(
            AgentWakeupRequest.ticket_id == ticket.id,
        )
    )).scalars().all()
    assert len(wakeups) == 1
    assert wakeups[0].source == "slurm_watcher"
    assert wakeups[0].payload["resource_row_id"] == job.id


@pytest.mark.asyncio
async def test_slurm_watcher_exposes_running_until_collect(session, monkeypatch) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="infer-slurm-running", run_id="r1", agent_id="inference",
        status="waiting_external", payload={}, inputs={},
    )
    job = InfraInstance(
        instance_id="12347", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "PENDING",
            "submission_committed": True,
        },
    )
    session.add_all([ticket, job])
    await session.commit()

    async def connection(*_args, **_kwargs):
        return {"host": "cluster", "port": 22, "user": "u"}

    async def running(*_args, **_kwargs):
        return "RUNNING", "0:0", "None", _ago(5)

    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", running)

    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "running"
    assert job.status == "ready"
    assert job.ready_at is not None
    assert job.meta["monitor_interval_seconds"] == 30
    messages = (await session.execute(select(TicketMessage).where(
        TicketMessage.ticket_id == ticket.id,
    ))).scalars().all()
    assert [message.body for message in messages] == [
        "Running: Slurm job 12347 started; Zevo will collect and validate its "
        "outputs after it finishes."
    ]


    # A finished submission heartbeat is normal while Slurm owns the work.
    session.add(HeartbeatRun(
        id="hb-slurm-running", ticket_id=ticket.id, agent_id="inference",
        driver="claude_cli", model="m", started_at=_ago(30),
        finished_at=_ago(20), exit_code=0, stdout_path="", stderr_path="",
        error_message="",
    ))
    await session.commit()
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    await session.refresh(ticket)
    assert ticket.status == "running"

    async def completed(*_args, **_kwargs):
        return "COMPLETED", "0:0", "None", _ago(1)

    job.meta = {**job.meta, "monitor_next_at": _ago(1).isoformat()}
    session.add(job)
    await session.commit()
    monkeypatch.setattr(reconciler, "_query_slurm_job", completed)
    assert await _reconcile_slurm_stage_jobs(session) == (1, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert job.status == "released"
    assert job.meta["collect_wakeup_queued"] is True
    # Terminal reconciliation is idempotent and never publishes Done; collect
    # still has to validate the actual outputs first.
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    messages = (await session.execute(select(TicketMessage).where(
        TicketMessage.ticket_id == ticket.id,
    ))).scalars().all()
    assert not any(message.body.startswith("Done:") for message in messages)


@pytest.mark.asyncio
async def test_slurm_watcher_observes_before_handoff_without_waking_ticket(
    session, monkeypatch,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler
    from zevo.engine.run.runner import _commit_slurm_submission

    ticket = Ticket(
        id="infer-early-observation", run_id="r1", agent_id="inference",
        status="running", payload={}, inputs={},
    )
    job = InfraInstance(
        instance_id="12348", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id,
        meta={
            "resource_request": True, "scheduler_state": "PENDING",
            "submission_heartbeat_id": "submit-activation",
        },
    )
    session.add_all([ticket, job])
    await session.commit()

    async def connection(*_args, **_kwargs):
        return {"host": "cluster", "port": 22, "user": "u"}

    async def running(*_args, **_kwargs):
        return "RUNNING", "", "", _ago(5)

    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", running)
    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    await session.refresh(job)
    await session.refresh(ticket)
    assert job.status == "ready"
    assert ticket.status == "running"
    assert not (await session.execute(select(AgentWakeupRequest).where(
        AgentWakeupRequest.ticket_id == ticket.id,
    ))).scalars().all()

    async def completed(*_args, **_kwargs):
        return "COMPLETED", "0:0", "", _ago(5)

    monkeypatch.setattr(reconciler, "_query_slurm_job", completed)
    job.meta = {**job.meta, "monitor_next_at": "2000-01-01T00:00:00+00:00"}
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    await session.refresh(job)
    assert job.meta["scheduler_state"] == "COMPLETED"
    assert job.released_at is None

    _commit_slurm_submission(
        job, heartbeat_id="submit-activation",
        stdout_path="/remote/ticket/slurm-%j.out",
        stderr_path="/remote/ticket/slurm-%j.err",
    )
    ticket.status = "waiting_external"
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    await session.refresh(ticket)
    assert ticket.status == "queued"


@pytest.mark.asyncio
async def test_slurm_watcher_recovers_lost_handoff_from_deferred_result(session) -> None:
    ticket = Ticket(
        id="infer-lost-handoff", run_id="r1", agent_id="inference",
        status="running", payload={}, inputs={},
    )
    heartbeat = HeartbeatRun(
        id="infer-submit-heartbeat", ticket_id=ticket.id,
        agent_id="inference", driver="codex_cli", model="m",
        started_at=_ago(100), finished_at=_ago(90), exit_code=0,
    )
    result = HeartbeatResult(
        ticket_id=ticket.id, heartbeat_id=heartbeat.id,
        agent_id="inference", status="deferred",
        output={"status": "deferred", "ticket_id": ticket.id},
    )
    job = InfraInstance(
        instance_id="12349", provider="cluster", status="ready",
        run_id="r1", ticket_id=ticket.id, ready_at=_ago(80),
        meta={
            "resource_request": True,
            "scheduler_state": "COMPLETED",
            "scheduler_exit_code": "0:0",
            "submission_heartbeat_id": heartbeat.id,
        },
    )
    session.add_all([ticket, heartbeat, result, job])
    await session.commit()

    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert job.status == "released"
    assert job.released_at is not None
    assert job.meta["submission_committed"] is True
    assert job.meta["collect_wakeup_queued"] is True
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0


@pytest.mark.asyncio
async def test_slurm_watcher_recovers_handoff_before_job_starts(
    session, monkeypatch,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="train-lost-handoff", run_id="r1", agent_id="train",
        status="waiting_external", payload={}, inputs={},
    )
    heartbeat = HeartbeatRun(
        id="train-submit-heartbeat", ticket_id=ticket.id,
        agent_id="train", driver="codex_cli", model="m",
        started_at=_ago(100), finished_at=_ago(90), exit_code=0,
    )
    job = InfraInstance(
        instance_id="12350", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id,
        meta={
            "resource_request": True,
            "scheduler_state": "PENDING",
            "submission_heartbeat_id": heartbeat.id,
        },
    )
    session.add_all([
        ticket, heartbeat, job,
        HeartbeatResult(
            ticket_id=ticket.id, heartbeat_id=heartbeat.id,
            agent_id="train", status="deferred",
            output={"status": "deferred", "ticket_id": ticket.id},
        ),
    ])
    await session.commit()

    async def connection(*_args, **_kwargs):
        return {"host": "cluster", "port": 22, "user": "u"}

    async def running(*_args, **_kwargs):
        return "RUNNING", "0:0", "None", _ago(5)

    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", running)

    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    await session.refresh(ticket)
    await session.refresh(job)
    assert job.meta["submission_committed"] is True
    assert ticket.status == "running"
    assert job.status == "ready"


@pytest.mark.asyncio
async def test_slurm_status_stream_persists_running_immediately(
    session, monkeypatch,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="infer-stream-running", run_id="r1", agent_id="inference",
        status="waiting_external", payload={}, inputs={},
    )
    job = InfraInstance(
        id="infra-stream-running", instance_id="22347", provider="cluster",
        status="provisioning", run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "PENDING",
            "monitor_interval_seconds": 120,
            "submission_committed": True,
        },
    )
    session.add_all([ticket, job])
    await session.commit()
    Session = async_sessionmaker(session.bind, expire_on_commit=False)
    monkeypatch.setattr(reconciler, "get_session_factory", lambda: Session)

    occurred_at = _ago(2)
    # Correct a scheduler timestamp that was rendered in site-local time but
    # arrived without a UTC offset before the event stream observed the job.
    job.ready_at = _ago(3600)
    await session.commit()
    assert await _record_slurm_status_event(
        row_id=job.id, job_id=job.instance_id, event="RUNNING",
        exit_code=None, occurred_at=occurred_at,
    ) is True

    ticket_id = ticket.id
    job_row_id = job.id
    session.expire_all()
    ticket = await session.get(Ticket, ticket_id)
    job = await session.get(InfraInstance, job_row_id)
    assert ticket.status == "running"
    assert job.status == "ready"
    ready_at = (
        job.ready_at
        if job.ready_at.tzinfo is not None
        else job.ready_at.replace(tzinfo=dt.timezone.utc)
    )
    assert abs((ready_at - occurred_at).total_seconds()) < 0.01
    assert job.meta["scheduler_state"] == "RUNNING"
    assert job.meta["status_stream_observed"] is True
    assert job.meta["monitor_interval_seconds"] == 30
    messages = (await session.execute(select(TicketMessage).where(
        TicketMessage.ticket_id == ticket.id,
    ))).scalars().all()
    assert len(messages) == 1
    assert messages[0].body.startswith("Running: Slurm job 22347 started")


@pytest.mark.asyncio
async def test_slurm_status_stream_prompts_terminal_confirmation(
    session, monkeypatch,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="train-stream-exited", run_id="r1", agent_id="train",
        status="running", payload={}, inputs={},
    )
    job = InfraInstance(
        id="infra-stream-exited", instance_id="32347", provider="cluster",
        status="ready", run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "RUNNING",
            "external_ticket_running": True,
            "submission_committed": True,
        },
    )
    session.add_all([ticket, job])
    await session.commit()
    Session = async_sessionmaker(session.bind, expire_on_commit=False)
    monkeypatch.setattr(reconciler, "get_session_factory", lambda: Session)

    assert await _record_slurm_status_event(
        row_id=job.id, job_id=job.instance_id, event="EXITED",
        exit_code=137, occurred_at=_ago(1),
    ) is True

    job_row_id = job.id
    session.expire_all()
    job = await session.get(InfraInstance, job_row_id)
    assert job.status == "ready"
    assert job.released_at is None
    assert job.meta["scheduler_state"] == "RUNNING"
    assert job.meta["scheduler_event_exit_pending"] is True
    assert job.meta["scheduler_event_exit_code"] == 137
    assert job.meta["monitor_interval_seconds"] == 5


@pytest.mark.asyncio
async def test_watcher_does_not_own_an_uncommitted_submission(
    session, monkeypatch,
) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="infer-submit-active", run_id="r1", agent_id="inference",
        status="running", payload={}, inputs={},
    )
    job = InfraInstance(
        id="infra-submit-active", instance_id="42347", provider="cluster",
        status="provisioning", run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "PENDING",
            "status_path": "/remote/infer-submit-active/.zevo-slurm-status",
        },
    )
    session.add_all([ticket, job])
    await session.commit()

    async def must_not_connect(*_args, **_kwargs):
        raise AssertionError("watcher started before runner committed submission")

    monkeypatch.setattr(reconciler, "_slurm_connection", must_not_connect)
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "running"
    assert job.status == "provisioning"


@pytest.mark.asyncio
async def test_committed_fast_job_queues_collect_after_submit_heartbeat(
    session,
) -> None:
    ticket = Ticket(
        id="infer-fast-complete", run_id="r1", agent_id="inference",
        status="running", payload={}, inputs={},
    )
    job = InfraInstance(
        id="infra-fast-complete", instance_id="52347", provider="cluster",
        status="released", run_id="r1", ticket_id=ticket.id,
        released_at=_ago(1),
        meta={
            "stage_job": True,
            "scheduler_state": "COMPLETED",
            "submission_committed": True,
        },
    )
    session.add_all([ticket, job])
    await session.commit()

    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert job.meta["collect_wakeup_queued"] is True
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0


@pytest.mark.asyncio
async def test_slurm_watcher_does_not_queue_beside_live_collect(session) -> None:
    ticket = Ticket(
        id="data-live-collect", run_id="r1", agent_id="data",
        status="running", payload={}, inputs={},
    )
    job = InfraInstance(
        id="infra-live-collect", instance_id="62347", provider="cluster",
        status="released", run_id="r1", ticket_id=ticket.id,
        released_at=_ago(1),
        meta={
            "stage_job": True,
            "scheduler_state": "COMPLETED",
            "submission_committed": True,
            # Deliberately absent: this is the legacy/concurrent-PATCH shape
            # that used to make the watcher schedule collect twice.
        },
    )
    heartbeat = HeartbeatRun(
        id="hb-live-collect", ticket_id=ticket.id, agent_id="data",
        driver="claude_cli", model="m", activation_phase="collect",
        started_at=_ago(30), stdout_path="", stderr_path="",
    )
    session.add_all([ticket, job, heartbeat])
    await session.commit()

    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(ticket)
    assert ticket.status == "running"
    wakeups = (await session.execute(
        select(AgentWakeupRequest).where(
            AgentWakeupRequest.ticket_id == ticket.id,
        )
    )).scalars().all()
    assert wakeups == []

    # Once the live collector really ends, the watcher remains the recovery
    # path for a ticket whose result was not terminalized.
    heartbeat.finished_at = _ago(1)
    heartbeat.exit_code = 1
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    await session.refresh(ticket)
    assert ticket.status == "queued"


@pytest.mark.asyncio
async def test_slurm_watcher_honors_persisted_backoff(session, monkeypatch) -> None:
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(
        id="infer-slurm-001", run_id="r1", agent_id="inference",
        status="waiting_external", payload={}, inputs={},
    )
    job = InfraInstance(
        instance_id="12346", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id,
        meta={
            "stage_job": True,
            "scheduler_state": "PENDING",
            "monitor_next_at": (_ago(-120)).isoformat(),
            "submission_committed": True,
        },
    )
    session.add_all([ticket, job])
    await session.commit()

    async def must_not_poll(*_args, **_kwargs):
        raise AssertionError("watcher ignored monitor_next_at")

    monkeypatch.setattr(reconciler, "_query_slurm_job", must_not_poll)
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(ticket)
    assert ticket.status == "waiting_external"


@pytest.mark.asyncio
@pytest.mark.parametrize('reason,retained', [
    ('[workload-retained] implementation failed', True),
    ('[workload-released] implementation failed', False),
    ('node failed', False),
])
async def test_workload_failure_and_allocation_loss_are_distinct(session, monkeypatch, reason, retained):
    import zevo.engine.run.scheduler.reconciler as reconciler
    ticket = Ticket(id='train-retained', run_id='r1', agent_id='train',
                    status='waiting_external', payload={}, inputs={})
    job = InfraInstance(instance_id='56789', provider='cluster', status='ready',
        run_id='r1', ticket_id=ticket.id,
        meta=dict(scheduler_state='RUNNING', submission_committed=True,
                  controller_directory='/allocation', controller_outcome_path='/allocation/outcomes/attempt.json'))
    session.add_all([ticket, job])
    await session.commit()
    async def connection(*args, **kwargs):
        return dict(host='cluster', port=22, user='u')
    async def failed(*args, **kwargs):
        assert kwargs['outcome_path'] == '/allocation/outcomes/attempt.json'
        return 'FAILED', '1:0', reason, None
    monkeypatch.setattr(reconciler, '_slurm_connection', connection)
    monkeypatch.setattr(reconciler, '_query_slurm_job', failed)
    assert await _reconcile_slurm_stage_jobs(session) == (1, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == 'queued'
    assert (job.released_at is None) is retained
    assert job.meta['scheduler_state'] == 'FAILED'
    assert job.meta['workload_terminal_observed_at']


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', ['exit', 'ssh', 'none'])
async def test_queue_timeout_keeps_allocation_until_scheduler_confirms(session, monkeypatch, failure):
    import zevo.engine.run.scheduler.reconciler as reconciler

    run = await session.get(Run, 'r1')
    run.max_queue_wait_hours = 1
    ticket = Ticket(id='data-timeout-001', run_id='r1', agent_id='data',
                    status='waiting_external', payload={})
    job = InfraInstance(instance_id='208374', provider='cluster', status='provisioning',
                        run_id='r1', ticket_id=ticket.id, created_at=_ago(7200),
                        meta={'stage_job': True, 'scheduler_state': 'PENDING',
                              'submission_committed': True,
                              'controller_outcome_path': '/allocation/outcome.json'})
    session.add_all([ticket, job])
    await session.commit()
    observed = 'PENDING'
    commands = []
    queries = []

    async def connection(*args, **kwargs):
        return {'host': 'cluster', 'user': 'u', 'port': 22, 'key': '/tmp/test-key'}

    async def query(**kwargs):
        queries.append(kwargs)
        return observed, '', '', None

    class Process:
        returncode = 127 if failure == 'exit' else 0

        async def communicate(self):
            return b'', b'scancel: command not found' if self.returncode else b''

    async def execute(*args, **kwargs):
        commands.append(args[-1])
        if failure == 'ssh':
            raise OSError('SSH disconnected')
        return Process()

    monkeypatch.setattr(reconciler, '_slurm_connection', connection)
    monkeypatch.setattr(reconciler, '_query_slurm_job', query)
    monkeypatch.setattr(reconciler.asyncio, 'create_subprocess_exec', execute)

    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    assert job.released_at is None
    assert ticket.status == 'waiting_external'
    assert job.meta['scheduler_state'] == 'PENDING'
    assert 'queue_timeout_requested_at' in job.meta
    assert ('cancellation_requested_at' in job.meta) == (failure == 'none')
    if failure != 'none':
        assert 'queue timeout scancel failed' in job.meta['monitor_error']
    assert 'module load default-environment' in commands[0]
    assert 'stage-job-identity-mismatch' in commands[0]

    # Starting after the timeout does not strand a job whose cancellation failed.
    observed = 'RUNNING'
    job.meta = {**job.meta, 'monitor_next_at': _ago(1).isoformat()}
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (1, 0)
    assert len(commands) == 2
    assert job.released_at is None
    assert ticket.status == 'running'
    assert 'outcome_path' not in queries[-1]  # query allocation, not child outcome

    # A stale child completion plus a failed provider query cannot release GPUs.
    async def unavailable(**kwargs):
        raise OSError('scheduler unavailable')

    monkeypatch.setattr(reconciler, '_query_slurm_job', unavailable)
    job.meta = {**job.meta, 'scheduler_state': 'COMPLETED',
                'monitor_next_at': _ago(1).isoformat()}
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    assert job.released_at is None
    assert ticket.status == 'running'
    assert len(commands) == 3

    monkeypatch.setattr(reconciler, '_query_slurm_job', query)
    observed = 'CANCELLED'
    job.meta = {**job.meta, 'monitor_next_at': _ago(1).isoformat()}
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (1, 1)
    assert job.released_at is not None
    assert ticket.status == 'queued'
    assert 'maximum queue wait' in job.release_reason
    assert len(commands) == 3


@pytest.mark.asyncio
async def test_synthetic_ui_pulse_does_not_refresh_cli_liveness(session):
    from zevo.engine.run.scheduler.reconciler import _last_sign_of_life, _aware
    await _mk(session, 'train-ui-pulse', started_ago=3600, chatter_ago=600)
    hb = (await session.execute(select(HeartbeatRun).where(
        HeartbeatRun.ticket_id == 'train-ui-pulse'))).scalar_one()
    real = (await session.execute(select(TranscriptEvent).where(
        TranscriptEvent.heartbeat_id == hb.id))).scalar_one()
    session.add(TranscriptEvent(heartbeat_id=hb.id, seq=2, type='heartbeat_alive',
                                payload={'silent_seconds': 600}, ts=_ago(0)))
    await session.commit()
    assert await _last_sign_of_life(session, hb) == _aware(real.ts)


@pytest.mark.asyncio
async def test_superseded_workload_is_released_without_repair_wakeup(session):
    ticket = Ticket(id='infer-replaced', run_id='r1', agent_id='inference', status='running', payload={}, inputs={})
    job = InfraInstance(
        instance_id='12350', provider='cluster', status='ready', run_id='r1', ticket_id=ticket.id,
        meta={'resource_request': True, 'scheduler_state': 'FAILED',
              'submission_committed': True, 'superseded_by_instruction_id': 'instruction-1'},
    )
    session.add_all([ticket, job])
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(job)
    await session.refresh(ticket)
    assert job.released_at is not None
    assert ticket.status == 'running'
    assert ticket.repair_attempts == 0
    assert not (await session.execute(select(AgentWakeupRequest).where(
        AgentWakeupRequest.ticket_id == ticket.id,
    ))).scalars().all()


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["optimization", "held_out_test"])
@pytest.mark.parametrize("outcome", ["COMPLETED", "FAILED"])
async def test_allocation_release_before_collect_keeps_watcher_ownership(
    session, monkeypatch, lane, outcome,
):
    """Allocation can finish between workload polling and the stuck sweep."""
    import zevo.engine.run.scheduler.reconciler as reconciler
    ticket = Ticket(id="infer-race", run_id="r1", agent_id="inference",
                    lane=lane, status="running", payload={}, inputs={})
    heartbeat = HeartbeatRun(
        id="hb-race", ticket_id=ticket.id, agent_id="inference",
        driver="claude_cli", model="m", activation_phase="repair",
        started_at=_ago(600), finished_at=_ago(300), exit_code=0,
    )
    job = InfraInstance(
        id="job-race", instance_id="953610", provider="cluster",
        status="ready", run_id="r1", ticket_id=ticket.id,
        meta={
            "resource_request": True, "scheduler_state": "RUNNING",
            "controller_directory": "/remote/controller",
            "controller_outcome_path": "/remote/controller/outcome.json",
            "submission_heartbeat_id": heartbeat.id,
            "submission_committed": True, "external_ticket_running": True,
            "scheduler_event_exit_pending": True,
            "scheduler_event_exit_code": 0 if outcome == "COMPLETED" else 1,
            "scheduler_event_exit_at": _ago(1).isoformat(),
            "monitor_next_at": _ago(-30).isoformat(),
        },
    )
    session.add_all([ticket, heartbeat, job])
    await session.commit()

    async def connection(*args, **kwargs):
        return {"host": "cluster", "user": "u", "port": 22}

    async def query(*args, **kwargs):
        if kwargs.get("outcome_path"):
            return outcome, "0:0" if outcome == "COMPLETED" else "1:0", "workload exited", _ago(300)
        return "COMPLETED", "0:0", "None", _ago(300)

    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", query)
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    assert await reconciler._reconcile_slurm_allocation_owners(session) == 1
    await session.refresh(job)
    assert job.released_at is not None
    assert job.meta["scheduler_state"] == "RUNNING"
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    await session.refresh(ticket)
    assert ticket.status == "running"

    job.meta = {**job.meta, "monitor_next_at": _ago(1).isoformat()}
    await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (1, 1)
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert job.meta["collect_wakeup_queued"] is True
    assert not job.meta.get("scheduler_event_exit_pending")
    wakes = (await session.execute(select(AgentWakeupRequest).where(
        AgentWakeupRequest.ticket_id == ticket.id,
    ))).scalars().all()
    assert len(wakes) == 1
    assert wakes[0].source == "slurm_watcher"
    assert wakes[0].payload["scheduler_state"] == outcome


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["collect", "uncommitted", "superseded", "newer_job"])
async def test_released_job_does_not_hide_abandoned_activation(session, monkeypatch, scenario):
    import zevo.engine.run.remote_jobs as remote_jobs

    async def no_remote_work(*args, **kwargs):
        return None

    monkeypatch.setattr(remote_jobs, "cancel_run_remote_jobs", no_remote_work)
    await _mk(session, "infer-abandoned", started_ago=600, finished=True)
    job = InfraInstance(
        id="old-job", instance_id="953610", provider="cluster", status="released",
        run_id="r1", ticket_id="infer-abandoned", released_at=_ago(10), created_at=_ago(300),
        meta={"resource_request": True, "scheduler_state": "COMPLETED",
              "submission_committed": True, "submission_heartbeat_id": "hb-infer-abandoned"},
    )
    if scenario == "collect":
        session.add(HeartbeatRun(
            id="hb-collect", ticket_id="infer-abandoned", agent_id="inference",
            driver="claude_cli", model="m", activation_phase="collect",
            started_at=_ago(100), finished_at=_ago(50), exit_code=1,
        ))
    elif scenario == "uncommitted":
        job.meta = {**job.meta, "submission_committed": False}
    elif scenario == "superseded":
        job.meta = {**job.meta, "superseded_by_instruction_id": "instruction"}
    else:
        session.add(InfraInstance(
            id="new-job", instance_id="953611", provider="cluster", status="released",
            run_id="r1", ticket_id="infer-abandoned", released_at=_ago(1),
            meta={"resource_request": True, "scheduler_state": "FAILED"},
        ))
    session.add(job)
    await session.commit()
    assert await _sweep_stuck_tickets(session, CUTOFF) == 1
    ticket = await session.get(Ticket, "infer-abandoned")
    if scenario == "collect":
        assert ticket.status == "repairing"
        assert job.meta["execution_repair"]["action"] == "collect"
        assert (await session.get(HeartbeatRun, "hb-collect")).finished_at is not None
        assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    else:
        assert ticket.status == "failed" and ticket.repair_route == "orchestrator"


@pytest.mark.asyncio
async def test_exit_75_after_monitor_recovery_queues_collection_once(session, monkeypatch):
    from unittest.mock import AsyncMock
    from types import SimpleNamespace
    import shlex
    import zevo.engine.run.scheduler.reconciler as reconciler

    ticket = Ticket(id="train-continuation", run_id="r1", agent_id="train",
                    status="running", payload={}, inputs={}, repair_attempts=7)
    job = InfraInstance(instance_id="210772", provider="cluster", status="ready",
                        run_id="r1", ticket_id=ticket.id, meta={
                            "stage_job": True, "submission_committed": True,
                            "scheduler_state": "RUNNING",
                            "monitor_error": "slurm-squeue-unavailable",
                            "scheduler_event_exit_pending": True,
                            "scheduler_event_exit_code": 75,
                            "controller_outcome_path": "/shared/outcome.json",
                        })
    session.add_all([ticket, job])
    await session.commit()
    monkeypatch.setattr(reconciler, "_slurm_connection", AsyncMock(return_value={
        "host": "cluster", "user": "u", "key": "/test/key", "env_setup": "true",
    }))
    output = b'QUEUE=\nACCOUNTING=COMPLETED|0:0|2026-10-07T22:09:52\nWORKLOAD={"exit_code":75}\n'
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(output, b"")))
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(reconciler.asyncio, "create_subprocess_exec", spawn)
    assert await _reconcile_slurm_stage_jobs(session) == (1, 1)
    command = shlex.split(spawn.call_args.args[-1])
    assert command[:2] == ["bash", "-lc"]
    assert "sacct" in command[2]
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == "queued"
    assert ticket.repair_attempts == 7
    assert (await session.get(Run, "r1")).status == "running"
    assert job.meta["scheduler_exit_code"] == "75:0"
    assert "monitor_error" not in job.meta
    assert job.meta["collect_wakeup_queued"] is True
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    wakes = (await session.execute(select(AgentWakeupRequest).where(
        AgentWakeupRequest.ticket_id == ticket.id))).scalars().all()
    assert len(wakes) == 1


@pytest.mark.asyncio
async def test_unlimited_queue_wait_does_not_cancel_old_pending_job(session, monkeypatch):
    import zevo.engine.run.scheduler.reconciler as reconciler
    run = await session.get(Run, "r1")
    run.max_queue_wait_hours = 0
    ticket = Ticket(id="data-unlimited", run_id="r1", agent_id="data",
                    status="waiting_external", payload={})
    job = InfraInstance(instance_id="208375", provider="cluster", status="provisioning",
        run_id="r1", ticket_id=ticket.id, created_at=_ago(10 * 24 * 3600),
        meta={"stage_job": True, "scheduler_state": "PENDING", "submission_committed": True,
              "controller_outcome_path": "/allocation/outcome.json"})
    session.add_all([ticket, job])
    await session.commit()
    async def connection(*args, **kwargs):
        return {"host": "cluster", "user": "u", "port": 22}
    async def query(**kwargs):
        return "PENDING", "", "Priority", None
    async def no_cancel(*args, **kwargs):
        raise AssertionError("Unlimited queue wait must not issue scancel")
    monkeypatch.setattr(reconciler, "_slurm_connection", connection)
    monkeypatch.setattr(reconciler, "_query_slurm_job", query)
    monkeypatch.setattr(reconciler.asyncio, "create_subprocess_exec", no_cancel)
    await _reconcile_slurm_stage_jobs(session)
    await session.refresh(job)
    assert "queue_timeout_requested_at" not in job.meta
    assert job.released_at is None
    assert ticket.status == "waiting_external"


@pytest.mark.asyncio
async def test_collect_publication_wins_over_stale_reconciler_snapshot(session, monkeypatch):
    from sqlalchemy import update
    await _mk(session, 'train-publishing', started_ago=120, finished=True)
    original = session.execute
    published = False

    async def interleaved(statement, *args, **kwargs):
        nonlocal published
        if getattr(statement, '_for_update_arg', None) is not None and not published:
            published = True
            # The runner commits after the sweep selected running tickets,
            # before the sweep takes its write lock. Preserve its valid model.
            await original(update(Ticket).where(Ticket.id == 'train-publishing')
                .values(status='succeeded').execution_options(synchronize_session=False))
            await session.commit()
        return await original(statement, *args, **kwargs)

    monkeypatch.setattr(session, 'execute', interleaved)
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    assert published
    assert (await session.get(Ticket, 'train-publishing')).status == 'succeeded'


@pytest.mark.asyncio
async def test_driver_exit_during_collect_validation_is_still_live(session):
    await _mk(session, 'train-validating', started_ago=120, chatter_ago=1)
    hb = await session.get(HeartbeatRun, 'hb-train-validating')
    hb.exit_code = 0  # Driver exited; engine has not published the result yet.
    await session.commit()
    assert hb.finished_at is None
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0

@pytest.mark.asyncio
async def test_premature_collect_handoff_survives_completion_and_queues_collect(session):
    from zevo.engine.run.runner import _return_slurm_collect_to_watcher
    ticket = Ticket(id='train-premature-collect', run_id='r1', agent_id='train', status='running', payload={}, inputs={})
    heartbeat = HeartbeatRun(id='premature-collect-hb', ticket_id=ticket.id, agent_id='train',
        driver='codex_cli', model='m', started_at=_ago(100), finished_at=_ago(90), exit_code=0)
    job = InfraInstance(instance_id='12399', provider='cluster', status='released',
        run_id='r1', ticket_id=ticket.id, released_at=_ago(10),
        meta={'resource_request': True, 'scheduler_state': 'COMPLETED', 'scheduler_exit_code': '0:0',
              'submission_committed': True, 'submission_heartbeat_id': 'original-submit',
              'collect_wakeup_queued': True})
    _return_slurm_collect_to_watcher(job, heartbeat_id=heartbeat.id)
    session.add_all([ticket, heartbeat, job])
    await session.commit()
    assert await _sweep_stuck_tickets(session, CUTOFF) == 0
    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    await session.refresh(ticket)
    await session.refresh(job)
    assert ticket.status == 'queued'
    assert job.meta['collect_wakeup_queued'] is True
    assert job.meta['submission_heartbeat_id'] == 'original-submit'


@pytest.mark.asyncio
@pytest.mark.parametrize('agent_id', ['data', 'train', 'inference', 'evaluation', 'registry', 'infrastructure'])
async def test_all_registered_stages_stream_and_drain_phases(session, monkeypatch, agent_id):
    import asyncio
    from zevo.engine.run.scheduler import reconciler
    ticket = Ticket(id=f'{agent_id}-r1-099', run_id='r1', agent_id=agent_id, status='running', payload={})
    row = InfraInstance(id=f'row-{agent_id}', run_id='r1', ticket_id=ticket.id,
                        provider='cluster', instance_id='123', status='ready')
    meta = {'submission_heartbeat_id': 'hb-stage',
            'status_path': f'/work/{ticket.id}/attempt-1/.zevo-slurm-status',
            'remote_workdir': f'/work/{ticket.id}/attempt-1',
            'log_path': f'/work/{ticket.id}/attempt-1/slurm-123.out'}
    seen = []
    async def connection(*args):
        return {'host': 'cluster', 'user': 'user'}
    async def stream(**kwargs):
        seen.append(kwargs)
    monkeypatch.setattr(reconciler, '_slurm_connection', connection)
    monkeypatch.setattr(reconciler, '_stream_slurm_status_events', stream)
    run = await session.get(Run, 'r1')
    assert await reconciler._ensure_slurm_status_stream(row=row, run=run, ticket=ticket,
                                                       meta=meta, session=session)
    await asyncio.sleep(0)
    assert seen[-1]['telemetry_path'] == meta['log_path']
    await reconciler._drain_terminal_telemetry(session, row=row, run=run, ticket=ticket, meta=meta)
    assert meta['telemetry_drained'] is True
    assert seen[-1]['replay_session'] is not session
    assert seen[-1]['replay_commit_batches'] is True

@pytest.mark.asyncio
async def test_remote_evaluation_markers_retain_suite_progress_metadata(session):
    ticket = Ticket(id='eval-progress', run_id='r1', agent_id='evaluation', status='running', payload={})
    heartbeat = HeartbeatRun(id='hb-eval-progress', ticket_id=ticket.id, agent_id='evaluation',
        driver='evaluation_runner', model='', activation_phase='submit',
        stdout_path='', stderr_path='', error_message='')
    session.add_all([ticket, heartbeat])
    await session.commit()
    for index, phase in enumerate(['suite_start', 'benchmark_complete']):
        await _persist_slurm_execution_marker(session, ticket_id=ticket.id,
            heartbeat=heartbeat, kind='progress', phase='scoring', attempt_id='eval-attempt',
            payload={'phase': phase, 'step': index, 'total': 16, 'benchmark_total': 16,
                'benchmark_name': 'A' if index else '',
                'completed_benchmarks': [{'id': 'test:0', 'name': 'A'}] if index else []})
    await session.flush()
    rows = (await session.execute(select(ExecutionEvent).where(
        ExecutionEvent.ticket_id == ticket.id, ExecutionEvent.event_type == 'progress'))).scalars().all()
    assert {row.extras['phase'] for row in rows} == {'suite_start', 'benchmark_complete'}
    assert all(row.extras['benchmark_total'] == 16 for row in rows)
    assert next(row for row in rows if row.extras['phase'] == 'benchmark_complete').extras['completed_benchmarks'] == [{'id': 'test:0', 'name': 'A'}]


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['instruction', 'repair', 'continue', 'submit', 'collect'])
@pytest.mark.parametrize('state', ['COMPLETED', 'FAILED'])
async def test_terminal_workload_cannot_take_ticket_from_live_activation(session, phase, state):
    ticket = Ticket(id='active-owner', run_id='r1', agent_id='data', status='running',
                    summary='Applying the new resource instruction')
    hb = HeartbeatRun(id='active-owner-hb', ticket_id=ticket.id, agent_id='data',
                      driver='mock', model='test', activation_phase=phase)
    job = InfraInstance(instance_id='old-job', run_id='r1', ticket_id=ticket.id,
        provider='cluster', status='ready', meta={'resource_request': True,
            'submission_committed': True, 'scheduler_state': state})
    session.add_all([ticket, hb, job]); await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(ticket); await session.refresh(job)
    assert ticket.status == 'running'
    assert ticket.summary == 'Applying the new resource instruction'
    assert job.released_at is not None
    assert not job.meta.get('collect_wakeup_queued')
    assert not (await session.scalars(select(AgentWakeupRequest).where(
        AgentWakeupRequest.ticket_id == ticket.id))).all()
    # Once the activation relinquishes ownership, collection is still possible.
    hb.finished_at = dt.datetime.now(dt.timezone.utc)
    ticket.status = 'waiting_external'; await session.commit()
    assert await _reconcile_slurm_stage_jobs(session) == (0, 1)
    assert await _reconcile_slurm_stage_jobs(session) == (0, 0)


@pytest.mark.asyncio
async def test_poll_refresh_preserves_instruction_supersession(session, monkeypatch):
    from sqlalchemy import update
    import zevo.engine.run.scheduler.reconciler as reconciler
    ticket = Ticket(id='replaced-owner', run_id='r1', agent_id='data', status='running')
    job = InfraInstance(id='replaced-job', instance_id='old-job', run_id='r1',
        ticket_id=ticket.id, provider='cluster', status='ready',
        meta={'resource_request': True, 'submission_committed': True,
              'scheduler_state': 'COMPLETED'})
    session.add_all([ticket, job]); await session.commit()
    original = session.scalars
    injected = False
    async def interleave(statement, *args, **kwargs):
        nonlocal injected
        if getattr(statement, '_for_update_arg', None) is not None and not injected:
            injected = True
            await session.execute(update(InfraInstance).where(InfraInstance.id == job.id)
                .values(meta={**job.meta, 'superseded_by_instruction_id': 'new-instruction'})
                .execution_options(synchronize_session=False))
            await session.commit()
        return await original(statement, *args, **kwargs)
    monkeypatch.setattr(session, 'scalars', interleave)
    assert await reconciler._reconcile_slurm_stage_jobs(session) == (0, 0)
    await session.refresh(job); await session.refresh(ticket)
    assert injected
    assert job.meta['superseded_by_instruction_id'] == 'new-instruction'
    assert ticket.status == 'running'
    assert not job.meta.get('collect_wakeup_queued')


@pytest.mark.asyncio
async def test_superseded_stream_event_updates_resource_only(session, monkeypatch):
    import zevo.engine.run.scheduler.reconciler as reconciler
    ticket = Ticket(id='stream-replaced', run_id='r1', agent_id='data',
                    status='waiting_external', summary='Waiting for replacement')
    job = InfraInstance(id='stream-old', instance_id='123', run_id='r1',
        ticket_id=ticket.id, provider='cluster', status='provisioning',
        meta={'resource_request': True, 'submission_committed': True,
              'superseded_by_instruction_id': 'instruction', 'scheduler_state': 'PENDING'})
    session.add_all([ticket, job]); await session.commit()
    monkeypatch.setattr(reconciler, 'get_session_factory',
                        lambda: async_sessionmaker(session.bind, expire_on_commit=False))
    assert await reconciler._record_slurm_status_event(row_id=job.id, job_id='123',
        event='RUNNING', exit_code=None, occurred_at=dt.datetime.now(dt.timezone.utc))
    await session.refresh(ticket); await session.refresh(job)
    assert ticket.status == 'waiting_external'
    assert ticket.summary == 'Waiting for replacement'
    assert job.meta['superseded_by_instruction_id'] == 'instruction'
    assert not (await session.scalars(select(TicketMessage).where(
        TicketMessage.ticket_id == ticket.id))).all()
