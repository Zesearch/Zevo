"""Admission barriers for work authored by an unfinished supervisor decision."""
from sqlalchemy import select

from zevo.db import Run, Ticket, TicketNotice

WAIT_CODE = "ticket.awaiting_supervisor_completion"


async def waiting(session, ticket) -> bool:
    if ticket.agent_id == "orchestrator":
        return False
    return await session.scalar(select(TicketNotice.id).where(
        TicketNotice.ticket_id == ticket.id, TicketNotice.code == WAIT_CODE,
    ).limit(1)) is not None


async def checkpoint_obligations(session, run):
    """Unfulfilled actions, derived from durable work rather than Agent prose."""
    obligations = []
    for key, stage in (run.lifecycle or {}).get("adaptive_checkpoints", {}).items():
        train = await session.get(Ticket, stage["request"]["ticket_id"], populate_existing=True)
        if (stage.get("resume_queued") or not train or train.run_id != run.id
                or train.status not in {"running", "waiting_external"}):
            continue
        infer = await session.get(Ticket, stage.get("inference_ticket_id") or "", populate_existing=True)
        if infer is None or infer.run_id != run.id:
            obligations.append((key, "inference"))
            continue
        if infer.status != "succeeded":
            continue  # Existing work owns progress, including its repair policy.
        evaluation = await session.get(Ticket, stage.get("evaluation_ticket_id") or "", populate_existing=True)
        if evaluation is None or evaluation.run_id != run.id:
            obligations.append((key, "evaluation"))
            continue
        decision = (run.lifecycle or {}).get("adaptive_training_requests", {}).get(key, {})
        if (evaluation.status == "succeeded" and stage.get("metrics_delivered")
                and decision.get("status") == "pending"):
            obligations.append((key, "decision"))
    return obligations


async def outcome_error(session, supervisor, output):
    """Validate committed effects for every supervisor, not just its action label."""
    run = await session.get(Run, supervisor.run_id)
    if not run:
        return "Supervisor Run is missing"
    await session.refresh(run)
    if output.action == "mark_done" and run.status not in {"success", "degraded"}:
        return "mark_done requires a committed terminal Run result"
    if output.action == "mark_failed" and run.status != "failed":
        return "mark_failed requires a committed failed Run result"
    if output.action == "emit_ticket":
        child = await session.get(Ticket, output.child_ticket_id, populate_existing=True)
        if (not child or child.run_id != run.id or child.agent_id == "orchestrator"
                or child.lane != "optimization"):
            return "emit_ticket must identify an existing optimization child in this Run"
    if run.status != "running" or run.cancel_requested_at is not None:
        return ""
    from zevo.engine.run.remeasurement import pending
    from zevo.engine.run.steering import instruction_gate_active
    if pending(run, "optimization") or await instruction_gate_active(session, run.id):
        return ""
    obligations = await checkpoint_obligations(session, run)
    if obligations:
        detail = "; ".join(f"{key}: {phase}" for key, phase in obligations)
        return ("Unfulfilled checkpoint handoff: " + detail
                + ". The training segment has yielded; create the missing child or record "
                  "the pending decision. A successful reply or wait is not a completed handoff.")
    # A child persisted during this activation is deliberately gated until it is
    # emitted. Returning wait would leave real work permanently behind that gate.
    children = (await session.scalars(select(Ticket).join(
        TicketNotice, TicketNotice.ticket_id == Ticket.id).where(
        Ticket.run_id == run.id, Ticket.lane == "optimization",
        Ticket.status == "queued", TicketNotice.code == WAIT_CODE))).all()
    if children and output.action == "wait":
        return "An existing child still awaits supervisor completion; emit that child before waiting"
    return ""
