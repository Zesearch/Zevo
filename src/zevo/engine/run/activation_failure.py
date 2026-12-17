"""Persist unexpected runner failures without leaving a stale running activation."""
from datetime import datetime, timezone
from functools import wraps
import asyncio
import logging

from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.exc import DBAPIError

from zevo.db import HeartbeatRun, HeartbeatResult, Run, Ticket
from zevo.contracts.tickets import TERMINAL_RUN_STATUSES

log = logging.getLogger(__name__)
ACTIVATION_KEY = 'zevo_active_heartbeat'


def track_activation_failures(run):
    @wraps(run)
    async def guarded(session, *args, **kwargs):
        session.info.pop(ACTIVATION_KEY, None)
        try:
            return await run(session, *args, **kwargs)
        except Exception as exc:
            # Cache scalars before rollback expires the ORM objects. Do not
            # accidentally close an activation belonging to an earlier call.
            identity = session.info.get(ACTIVATION_KEY)
            if identity:
                factory = async_sessionmaker(session.bind, expire_on_commit=False)
                try:
                    await session.rollback()
                except DBAPIError:
                    log.warning('Database unavailable while rolling back %s', identity)
                try:
                    await persist_failure_with_retry(factory, identity, exc)
                except Exception:
                    log.exception('Could not persist runner failure for %s', identity)
            raise
        finally:
            session.info.pop(ACTIVATION_KEY, None)
    return guarded


async def persist_failure_with_retry(factory, identity, error):
    # A database restart can break both publication and its error handler.
    # Retry only failure persistence, never the Agent or remote submission.
    for attempt, delay in enumerate((0, 2, 5, 10, 20)):
        if delay:
            await asyncio.sleep(delay)
        try:
            return await persist_activation_failure(factory, identity, error)
        except DBAPIError:
            if attempt == 4:
                raise


async def recover_completed_collection(db, run, ticket, hb):
    """Retry collection of the same terminal workload, never its execution."""
    from zevo.engine.run.runner import _latest_slurm_resource_request
    from zevo.engine.run.failure_policy import MAX_REPAIR_ATTEMPTS
    from zevo.engine.run.repair_progress import record_execution_repair
    from zevo.engine.run.wakeup import queue_wakeup
    from zevo.engine.run.steering import instruction_gate_active

    phase = (hb.resolved_config or {}).get("execution_phase") or hb.activation_phase
    if (run is None or run.status != "running" or run.cancel_requested_at is not None
            or phase not in {"collect", "remeasure_collect"}
            or ticket.agent_id not in {"data", "train", "inference", "evaluation", "registry"}
            or int(ticket.repair_attempts or 0) >= MAX_REPAIR_ATTEMPTS
            or await instruction_gate_active(db, run.id)):
        return False
    row = await _latest_slurm_resource_request(db, ticket)
    meta = (row.meta or {}) if row else {}
    if (str(meta.get("scheduler_state") or "").split(" ")[0].upper() != "COMPLETED"
            or meta.get("superseded_by_instruction_id")
            or int(meta.get("collection_recoveries") or 0) >= 3):
        return False
    # This marker makes input binding choose collect, even if status is now
    # repairing. It cannot authorize another allocation or submit attempt.
    record_execution_repair(row, action="collect", reason="Recover interrupted result registration",
                            heartbeat_id=hb.id)
    row.meta = {**row.meta, "collection_recoveries": int(meta.get("collection_recoveries") or 0) + 1}
    ticket.status = "repairing"
    ticket.repair_route = "self"
    ticket.repair_attempts = int(ticket.repair_attempts or 0) + 1
    ticket.summary = "Recovering result collection from the completed workload"
    db.add(HeartbeatResult(ticket_id=ticket.id, heartbeat_id=hb.id, agent_id=ticket.agent_id,
        status="failed", output={"status": "failed", "ticket_id": ticket.id,
                                 "error_message": hb.error_message, "recovery": "collect"}))
    await queue_wakeup(db, agent_id=ticket.agent_id, ticket_id=ticket.id, source="retry",
        reason=ticket.summary, payload={"repair_attempt": ticket.repair_attempts})
    return True


async def persist_activation_failure(factory, identity, error, *, allow_finished=False):
    # SQLAlchemy's full exception includes SQL parameter values. Persist only
    # the database exception text, not arbitrary artifact contents/parameters.
    cause = getattr(error, 'orig', None) or error
    message = f'Runner failed: {type(error).__name__}: {cause}'[:2000]
    ticket_id, heartbeat_id = identity
    async with factory() as db:
        ticket = (await db.scalars(select(Ticket).where(
            Ticket.id == ticket_id).with_for_update())).one_or_none()
        hb = await db.get(HeartbeatRun, heartbeat_id)
        if (ticket is None or hb is None or hb.ticket_id != ticket_id
                or (hb.finished_at and not allow_finished)):
            return
        hb.finished_at = datetime.now(timezone.utc)
        hb.exit_code = -1
        hb.error_message = message
        newest = (await db.scalars(select(HeartbeatRun.id).where(
            HeartbeatRun.ticket_id == ticket_id).order_by(
                HeartbeatRun.started_at.desc()).limit(1))).first()
        # Preserve cancellation, external jobs, completed results, and any
        # newer activation. A backend failure still needs a bounded diagnosis;
        # it does not authorize an Agent to modify engine code.
        retry = False
        handled = False
        run = await db.get(Run, ticket.run_id)
        if newest == heartbeat_id and ticket.status == 'running':
            if await recover_completed_collection(db, run, ticket, hb):
                return
            ticket.status = 'failed'
            ticket.error_message = message
            ticket.summary = message
            if run is not None and run.status not in TERMINAL_RUN_STATUSES:
                from zevo.engine.run.runner import _apply_ticket_failure_policy
                retry = await _apply_ticket_failure_policy(
                    db, ticket, error_message=message, origin='runner',
                    can_diagnose=hb.driver not in {'evaluation_runner', 'holdout_data_runner'},
                )
                handled = True
                db.add(HeartbeatResult(
                    ticket_id=ticket.id, heartbeat_id=hb.id, agent_id=ticket.agent_id,
                    status='failed', output={'status': 'failed', 'ticket_id': ticket.id,
                                             'error_message': message},
                ))
            else:
                ticket.repair_route = 'terminal'
        await db.commit()
        if handled:
            from zevo.engine.run.runner import _queue_ticket_repair, _maybe_wake_supervisor
            if retry:
                await _queue_ticket_repair(db, ticket)
            else:
                await _maybe_wake_supervisor(db, ticket)
