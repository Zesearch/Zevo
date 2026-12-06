"""GET /heartbeats, GET /heartbeats/{id}, GET /heartbeats/{id}/stdout.

Lets the UI + CLI stream the per-heartbeat transcript (agent stdout).
Polling-based for v1; SSE/WebSocket can come later if needed.
"""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from zevo.api.database import get_db
from zevo.api.ui_access import is_trusted_ui_request
from zevo.db import AgentWakeupRequest, HeartbeatResult, HeartbeatRun, Run
from zevo.contracts.tickets import TERMINAL_RUN_STATUSES
from zevo.db.models import Ticket


router = APIRouter()


async def _by_id_prefix(db: AsyncSession, heartbeat_id: str) -> HeartbeatRun | None:
    """Look a heartbeat up by full id OR short id-prefix.

    The prefix is escaped so `%`/`_` in the path match literally instead of
    acting as LIKE wildcards, and an ambiguous prefix resolves to the NEWEST
    matching heartbeat (`.first()` after ordering) rather than raising
    MultipleResultsFound and 500ing.
    """
    escaped = (
        heartbeat_id.replace("\\", "\\\\").replace("%", r"\%").replace("_", r"\_")
    )
    return (await db.execute(
        select(HeartbeatRun)
        .where(HeartbeatRun.id.like(escaped + "%", escape="\\"))
        .order_by(desc(HeartbeatRun.started_at))
        .limit(1)
    )).scalars().first()


class MidTrainingActivationDTO(BaseModel):
    phase: str = "decision"
    request_id: str
    train_ticket_id: str
    step: int
    action: str = ""
    next_step: int | None = None


class HeartbeatDTO(BaseModel):
    id: str
    ticket_id: str
    agent_id: str
    driver: str
    model: str
    started_at: str
    finished_at: str = ""
    exit_code: int
    error_message: str = ""
    stdout_path: str = ""
    stdout_size_bytes: int = 0
    is_live: bool = False  # finished_at is null
    # Per-heartbeat usage + cost.
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    reasoning_output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    # The immutable operation executed by this heartbeat. It is stored on the
    # heartbeat so the audit record never depends on mutable display state.
    operation: str = ""
    activation_phase: str = ""
    execution_phase: str = ""
    execution_transport: str = ""
    training_finalization: bool = False
    # A compact, UI-safe projection of an Orchestrator result. The Timeline
    # needs the real action/child to represent sequential supervision.
    action: str = ""
    action_summary: str = ""
    child_ticket_id: str = ""
    mid_training: MidTrainingActivationDTO | None = None
    repair_source_ticket_id: str = ""
    repair_source_agent_id: str = ""
    repair_target_ticket_ids: list[str] = Field(default_factory=list)
    repair_only: bool = False


def _dto(h: HeartbeatRun, result_output: dict | None = None, mid_training: dict | None = None,
         training_finalization: bool = False, repair_source: dict | None = None,
         include_stdout_size: bool = True) -> HeartbeatDTO:
    size = 0
    is_live = h.finished_at is None
    if include_stdout_size and h.stdout_path:
        p = Path(h.stdout_path)
        if p.exists():
            try:
                size = p.stat().st_size
            except OSError:
                size = 0
    output = result_output if isinstance(result_output, dict) else {}
    child_id = str(output.get("child_ticket_id") or "")
    cfg = h.resolved_config or {}
    targets = cfg.get("repair_target_ticket_ids", []) if h.agent_id == "orchestrator" else []
    repair_only = bool(targets and h.finished_at and output.get("action") == "wait"
        and not child_id and not cfg.get("orchestration_child_ticket_ids") and not mid_training)
    return HeartbeatDTO(
        repair_target_ticket_ids=targets, repair_only=repair_only,
        repair_source_ticket_id=(repair_source or {}).get("ticket_id", ""),
        repair_source_agent_id=(repair_source or {}).get("agent_id", ""),
        mid_training=mid_training,
        id=h.id, ticket_id=h.ticket_id, agent_id=h.agent_id,
        driver=h.driver, model=h.model,
        started_at=h.started_at.isoformat() if h.started_at else "",
        finished_at=h.finished_at.isoformat() if h.finished_at else "",
        exit_code=h.exit_code, error_message=h.error_message or "",
        stdout_path=h.stdout_path or "",
        stdout_size_bytes=size,
        is_live=is_live,
        input_tokens=int(h.input_tokens or 0),
        output_tokens=int(h.output_tokens or 0),
        cached_input_tokens=int(h.cached_input_tokens or 0),
        reasoning_output_tokens=int(h.reasoning_output_tokens or 0),
        estimated_cost_usd=float(h.estimated_cost_usd or 0.0),
        operation=str(h.operation or output.get("operation") or ""),
        activation_phase=str(h.activation_phase or ""),
        execution_phase=str((h.resolved_config or {}).get("execution_phase") or ""),
        execution_transport=str((h.resolved_config or {}).get("execution_transport") or ""),
        training_finalization=training_finalization,
        action=str(output.get("action") or "") if h.agent_id == "orchestrator" else "",
        action_summary=str(output.get("summary") or "") if h.agent_id == "orchestrator" else "",
        child_ticket_id=child_id if h.agent_id == "orchestrator" else "",
    )


async def _repair_sources(db: AsyncSession, rows: list[HeartbeatRun]) -> dict[str, dict]:
    """Use activation provenance, never today's mutable child/supervisor status."""
    supervisors = [row for row in rows if row.agent_id == "orchestrator"
                   and row.activation_phase != "instruction"]
    if not supervisors:
        return {}
    wakes = (await db.scalars(select(AgentWakeupRequest).where(
        AgentWakeupRequest.heartbeat_run_id.in_([row.id for row in supervisors]),
    ).order_by(AgentWakeupRequest.created_at))).all()
    payloads = {wake.heartbeat_run_id: wake.payload or {} for wake in wakes}
    contexts = {}
    for row in supervisors:
        cfg = row.resolved_config or {}
        payload = payloads.get(row.id, {})
        trigger = cfg.get("orchestration_trigger", payload.get("orchestration_trigger"))
        if not isinstance(trigger, dict):
            # Older engine wakes have a structured completion identity even
            # though they predate the activation snapshot.
            parts = str(payload.get("optimization_completion_key") or "").split(":")
            trigger = {"ticket_id": parts[0], "status": parts[-1]} if len(parts) == 3 else {}
        if trigger.get("status") == "failed" and trigger.get("ticket_id"):
            contexts[row.id] = trigger
    ids = {row.ticket_id for row in supervisors} | {c["ticket_id"] for c in contexts.values()}
    tickets = {t.id: t for t in (await db.scalars(select(Ticket).where(Ticket.id.in_(ids)))).all()}
    result = {}
    for row in supervisors:
        source = tickets.get(contexts.get(row.id, {}).get("ticket_id"))
        owner = tickets.get(row.ticket_id)
        if source and owner and source.run_id == owner.run_id and source.lane == owner.lane == "optimization":
            result[row.id] = {"ticket_id": source.id, "agent_id": source.agent_id}
    return result


async def _result_outputs(
    db: AsyncSession, heartbeat_ids: list[str],
) -> dict[str, dict]:
    if not heartbeat_ids:
        return {}
    rows = (await db.execute(
        select(HeartbeatResult.heartbeat_id, HeartbeatResult.output)
        .where(HeartbeatResult.heartbeat_id.in_(heartbeat_ids))
        .order_by(HeartbeatResult.created_at)
    )).all()
    return {
        heartbeat_id: output
        for heartbeat_id, output in rows
        if isinstance(output, dict)
    }


async def _adaptive_lifecycles(db: AsyncSession, ticket_ids) -> dict[str, dict]:
    # Timeline labels need two small branches, never generation samples or
    # the complete lifecycle repeated for every supervisor ticket.
    rows = (await db.execute(select(Ticket.id,
        Run.lifecycle["adaptive_training_requests"], Run.lifecycle["adaptive_checkpoints"])
        .join(Run, Run.id == Ticket.run_id).where(Ticket.id.in_(ticket_ids)))).all()
    return {id: {"adaptive_training_requests": requests or {}, "adaptive_checkpoints": checkpoints or {}}
            for id, requests, checkpoints in rows}


async def _mid_training_contexts(db: AsyncSession, rows: list[HeartbeatRun]) -> dict[str, dict]:
    ids = {row.ticket_id for row in rows if row.agent_id == "orchestrator"}
    if not ids:
        return {}
    lifecycles = await _adaptive_lifecycles(db, ids)
    contexts = {}
    for row in rows:
        requests = (lifecycles.get(row.ticket_id) or {}).get("adaptive_training_requests", {})
        context = (row.resolved_config or {}).get("mid_training")
        if not isinstance(context, dict):
            accepted = [(key, value) for key, value in requests.items() if value.get("decision_heartbeat_id") == row.id]
            if len(accepted) != 1:
                continue
            key, value = accepted[0]
            context = {"request_id": key, "train_ticket_id": value["ticket_id"], "step": value["step"]}
        if context.get("phase"):
            stage = (lifecycles.get(row.ticket_id) or {}).get("adaptive_checkpoints", {}).get(context.get("request_id"), {})
            req = stage.get("request", {})
            if req.get("ticket_id") == context.get("train_ticket_id") and req.get("step") == context.get("step"):
                contexts[row.id] = {**context, "action": "", "next_step": None}
            continue
        request = requests.get(context.get("request_id"))
        if not request or request.get("ticket_id") != context.get("train_ticket_id") or request.get("step") != context.get("step"):
            continue
        decision = (request.get("decision") or {}) if request.get("decision_heartbeat_id") == row.id else {}
        contexts[row.id] = {"request_id": context["request_id"], "train_ticket_id": request["ticket_id"],
                            "step": request["step"], "action": decision.get("action", ""), "next_step": decision.get("next_step")}
    from zevo.engine.run.adaptive_history import legacy_contexts
    legacy = await legacy_contexts(db, [row for row in rows if row.id not in contexts], lifecycles)
    contexts.update(legacy)
    return contexts


async def _training_finalizations(db: AsyncSession, rows: list[HeartbeatRun]) -> dict[str, bool]:
    """Use activation snapshots; recover old plan-end resumes from scored work.

    The completed Evaluation must precede this activation. A later final score
    must never relabel earlier training continuations on the same ticket.
    """
    trains = [row for row in rows if row.agent_id == "train"]
    flags = {row.id: (row.resolved_config or {})["training_finalization"] is True
             for row in trains if "training_finalization" in (row.resolved_config or {})}
    legacy = [row for row in trains if row.id not in flags and row.activation_phase == "continue"]
    if not legacy:
        return flags
    lifecycles = await _adaptive_lifecycles(db, {row.ticket_id for row in legacy})
    from zevo.engine.run.adaptive_training import is_training_finalization
    for row in legacy:
        lifecycle = lifecycles.get(row.ticket_id) or {}
        for key, stage in lifecycle.get("adaptive_checkpoints", {}).items():
            req = stage.get("request", {})
            if (req.get("step") != req.get("planned_steps")
                    or not is_training_finalization(lifecycle, row.ticket_id, key)):
                continue
            # Compare timestamps in SQL to support both SQLite and PostgreSQL.
            scored = (await db.execute(select(HeartbeatResult.id).where(
                HeartbeatResult.ticket_id == stage.get("evaluation_ticket_id"),
                HeartbeatResult.status == "succeeded",
                HeartbeatResult.created_at <= row.started_at,
            ).limit(1))).first()
            if scored:
                flags[row.id] = True
                break
    return flags


async def _heartbeat_is_visible(
    db: AsyncSession, heartbeat: HeartbeatRun, request: Request,
) -> bool:
    if is_trusted_ui_request(request):
        return True
    row = (await db.execute(
        select(Ticket.lane, Run.status)
        .join(Run, Run.id == Ticket.run_id)
        .where(Ticket.id == heartbeat.ticket_id)
    )).first()
    return bool(
        row is None
        or row.lane != "held_out_test"
        or row.status in TERMINAL_RUN_STATUSES
    )


@router.get("/heartbeats", response_model=list[HeartbeatDTO])
async def list_heartbeats(
    request: Request,
    agent_id: str = "",
    ticket_id: str = "",
    include_repairs: bool = False,
    run_id: str = "",
    limit: int = Query(50, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
) -> list[HeartbeatDTO]:
    """Heartbeats, newest first.

    `run_id` filters to one run's heartbeats via its tickets. Without it a
    caller that wants a run's totals has to pull a global window and filter in
    the browser — which is right only while that window still reaches back far
    enough, and silently under-reports once it doesn't.
    """
    q = select(HeartbeatRun)
    if not is_trusted_ui_request(request):
        visible_ticket_ids = (
            select(Ticket.id)
            .join(Run, Run.id == Ticket.run_id)
            .where(
                (Ticket.lane != "held_out_test")
                | Run.status.in_(TERMINAL_RUN_STATUSES)
            )
        )
        q = q.where(HeartbeatRun.ticket_id.in_(visible_ticket_ids))
    q = q.order_by(desc(HeartbeatRun.started_at)).limit(limit)
    if agent_id:
        q = q.where(HeartbeatRun.agent_id == agent_id)
    if ticket_id:
        q = q.where(HeartbeatRun.ticket_id == ticket_id)
    if run_id:
        q = q.where(HeartbeatRun.ticket_id.in_(
            select(Ticket.id).where(Ticket.run_id == run_id)
        ))
    rows = (await db.execute(q)).scalars().all()
    if ticket_id and include_repairs:
        target = await db.get(Ticket, ticket_id)
        # Only optimization reviews can be associated with public stages.
        # Do not use caller-provided run_id to cross a Ticket visibility boundary.
        if target is not None and target.lane == "optimization" and (not run_id or target.run_id == run_id):
            reviews = (await db.scalars(select(HeartbeatRun).join(Ticket, Ticket.id == HeartbeatRun.ticket_id).where(
                Ticket.run_id == target.run_id, Ticket.lane == "optimization",
                HeartbeatRun.agent_id == "orchestrator",
            ).order_by(HeartbeatRun.started_at.desc()).limit(limit))).all()
            rows = sorted({row.id: row for row in [*rows, *[
                h for h in reviews if ticket_id in (h.resolved_config or {}).get("repair_target_ticket_ids", [])
            ]]}.values(), key=lambda h: h.started_at, reverse=True)[:limit]
    outputs = await _result_outputs(db, [row.id for row in rows])
    contexts = await _mid_training_contexts(db, rows)
    finalizations = await _training_finalizations(db, rows)
    repairs = await _repair_sources(db, rows)
    return [_dto(row, outputs.get(row.id), contexts.get(row.id), finalizations.get(row.id, False), repairs.get(row.id), include_stdout_size=False) for row in rows]


@router.get("/heartbeats/{heartbeat_id}", response_model=HeartbeatDTO)
async def get_heartbeat(
    heartbeat_id: str, request: Request, db: AsyncSession = Depends(get_db),
) -> HeartbeatDTO:
    # Accept short id-prefix too
    r = await _by_id_prefix(db, heartbeat_id)
    if r is None:
        raise HTTPException(404, f"heartbeat {heartbeat_id} not found")
    if not await _heartbeat_is_visible(db, r, request):
        raise HTTPException(404, f"heartbeat {heartbeat_id} not found")
    outputs = await _result_outputs(db, [r.id])
    contexts = await _mid_training_contexts(db, [r])
    finalizations = await _training_finalizations(db, [r])
    repairs = await _repair_sources(db, [r])
    return _dto(r, outputs.get(r.id), contexts.get(r.id), finalizations.get(r.id, False), repairs.get(r.id))


@router.post("/heartbeats/{heartbeat_id}/cancel")
async def cancel_heartbeat(
    heartbeat_id: str,
    db: AsyncSession = Depends(get_db),
) -> dict:
    """Kill the agent subprocess for a running heartbeat.

    Also marks the ticket as 'cancelled' so the UI/reconciler see a
    clean terminal state. If the heartbeat has already finished, this
    is a no-op.
    """
    r = await _by_id_prefix(db, heartbeat_id)
    if r is None:
        raise HTTPException(404, f"heartbeat {heartbeat_id} not found")
    if r.finished_at is not None:
        return {"status": "already_finished", "heartbeat_id": r.id}

    from zevo.engine.run import process_registry
    # Two keys: a CLI driver's own subprocess is under the heartbeat id, an
    # in-process driver's shell commands are under the ticket id.
    killed = process_registry.cancel(r.id) | process_registry.cancel(r.ticket_id)

    # Even if we can't kill (different process, already gone), mark
    # the ticket cancelled so the dashboard is honest.
    from zevo.db import Ticket
    tk = (await db.execute(
        select(Ticket).where(Ticket.id == r.ticket_id)
    )).scalar_one_or_none()
    if tk is not None and tk.status in ("queued", "running", "repairing", "awaiting_input", "waiting_external"):
        tk.status = "cancelled"
        tk.error_message = "cancelled by user"
        await db.commit()
    remote_job = None
    if tk is not None:
        from zevo.engine.run.remote_jobs import cancel_ticket_remote_job
        remote_job = await cancel_ticket_remote_job(db, tk)

    return {
        "status": "cancelled" if killed else "marked_cancelled",
        "heartbeat_id": r.id,
        "process_killed": killed,
        "remote_job": remote_job,
    }


def _read_stdout(path: Path, tail: int) -> str:
    try:
        if tail <= 0:
            return path.read_text(encoding="utf-8", errors="replace")
        # Seek backwards instead of reading gigabytes for a short tail.
        with path.open("rb") as handle:
            handle.seek(0, 2)
            position = handle.tell()
            chunks = []
            lines = 0
            while position > 0 and lines <= tail:
                size = min(position, 65536)
                position -= size
                handle.seek(position)
                chunk = handle.read(size)
                chunks.append(chunk)
                lines += chunk.count(b"\n")
        return "\n".join(b"".join(reversed(chunks)).decode("utf-8", errors="replace").splitlines()[-tail:])
    except FileNotFoundError:
        return ""


@router.get("/heartbeats/{heartbeat_id}/stdout", response_class=PlainTextResponse)
async def heartbeat_stdout(
    heartbeat_id: str,
    request: Request,
    tail: int = Query(default=0, description="If >0, return only the last N lines."),
    db: AsyncSession = Depends(get_db),
) -> str:
    r = await _by_id_prefix(db, heartbeat_id)
    if r is None:
        raise HTTPException(404, f"heartbeat {heartbeat_id} not found")
    if not await _heartbeat_is_visible(db, r, request):
        raise HTTPException(404, f"heartbeat {heartbeat_id} not found")
    if not r.stdout_path:
        return ""
    from fastapi.concurrency import run_in_threadpool
    return await run_in_threadpool(_read_stdout, Path(r.stdout_path), tail)
