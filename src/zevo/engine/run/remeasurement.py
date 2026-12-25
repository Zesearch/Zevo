"""Engine-owned, transactional replacement of a lane's measurement cohort.

Only token allowances change. Prompts, questions, sampling and runtime context
stay frozen. Results remain private until every checkpoint has been rescored.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from weakref import WeakValueDictionary
from copy import deepcopy
import csv
from datetime import datetime, timezone
import math
import logging
from pathlib import Path
from uuid import uuid4
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession

from zevo.contracts.configuration import InferenceRunConfig, load_inference_config, inference_execution_contract
from zevo.contracts.inference import GenerationDiagnostics
from zevo.contracts.length_calibration import prediction_outputs, repetition_evidence
from zevo.db.lifecycle_writes import LifecycleConflict
from zevo.db.models import Run, ScoreEvent, Ticket, TicketNotice, WorkProduct, HeartbeatRun

KEY = "token_budget_remeasurements"
from zevo.contracts.length_calibration import DEFAULT_POLICY, calibration_policy

THRESHOLD = DEFAULT_POLICY["max_truncation_percent"] / 100
NO_IMPROVEMENT_LIMIT = 2
MIN_RELATIVE_TRUNCATION_DROP = 0.10
Batch = dict[str, Any]
SUCCESS = {"succeeded", "degraded"}
TERMINAL = SUCCESS | {"failed", "cancelled", "skipped"}


# Advancement commits several times. A row lock alone cannot protect the
# detached batch across those commits. Serialize both lanes of a Run because
# they share the lifecycle JSON, on a dedicated connection that keeps its lock.
_local_advance_locks = WeakValueDictionary()


@asynccontextmanager
async def _advancement_lock(session: AsyncSession, run_id: str):
    engine = session.bind.engine if isinstance(session.bind, AsyncConnection) else session.bind
    if engine.dialect.name != "postgresql":
        key = (asyncio.get_running_loop(), engine, run_id)
        lock = _local_advance_locks.setdefault(key, asyncio.Lock())
        if lock.locked():
            yield False
            return
        async with lock:
            yield True
        return
    async with engine.connect() as connection:
        key = f"measurement-advance:{run_id}"
        try:
            acquired = bool((await connection.execute(
                text("SELECT pg_try_advisory_lock(hashtext(:key))"), {"key": key}
            )).scalar())
        except BaseException:
            # Acquisition may have reached PostgreSQL before cancellation.
            await connection.invalidate()
            raise
        try:
            yield acquired
        finally:
            if acquired:
                try:
                    await connection.execute(
                        text("SELECT pg_advisory_unlock(hashtext(:key))"), {"key": key})
                except BaseException:
                    # Never return a connection still holding a session lock.
                    await connection.invalidate()
                    raise


def batches(run: Run) -> list[Batch]:
    from zevo.engine.run.measurement_storage import read_batches
    return read_batches(run)


def pending(run: Run, lane: str | None = None) -> Batch | None:
    return next((b for b in batches(run)
                 if b["status"] in {"running", "paused"}
                 and (lane is None or b["lane"] == lane)), None)


def replay_ids(batch: Batch) -> set[str]:
    from zevo.engine.run.measurement_storage import StoredBatch
    if isinstance(batch, StoredBatch):
        batch = batch.index
    return {v for item in batch.get("cohort", []) for v in
            (item.get("inference_id"), item.get("evaluation_id")) if v}


def is_replay(run: Run, ticket: Ticket) -> bool:
    return any(ticket.id in replay_ids(b) for b in batches(run))


def inference_waits_for_revision(run: Run, ticket: Ticket) -> bool:
    """Do not resolve a new inference contract from a partially replayed cohort."""
    return ticket.agent_id == "inference" and any(
        b["status"] in {"running", "paused"}
        and b["lane"] == ticket.lane
        and b["base_model"] == (ticket.payload or {}).get("base_model")
        and ticket.id not in replay_ids(b)
        for b in batches(run)
    )


async def _release_waiting_inference(session: AsyncSession, run: Run, lane: str) -> None:
    from zevo.db.models import AgentWakeupRequest
    from zevo.engine.run.wakeup import queue_wakeup

    rows = (await session.execute(
        select(AgentWakeupRequest, Ticket).join(Ticket, Ticket.id == AgentWakeupRequest.ticket_id)
        .where(Ticket.run_id == run.id, Ticket.lane == lane,
               Ticket.agent_id == "inference", AgentWakeupRequest.status == "deferred")
    )).all()
    for wake, ticket in rows:
        if (wake.payload or {}).get("deferred_reason") != "inference_measurement_revision_pending":
            continue
        if inference_waits_for_revision(run, ticket):
            continue
        wake.status = "completed"
        if ticket.status not in TERMINAL:
            await queue_wakeup(
                session, agent_id=ticket.agent_id, ticket_id=ticket.id,
                source=wake.source, trigger_detail=wake.trigger_detail, reason=wake.reason,
                payload={k: v for k, v in (wake.payload or {}).items() if k != "deferred_reason"},
            )
    await session.commit()


def is_unpublished_replay(run: Run, ticket: Ticket) -> bool:
    latest = next((b for b in reversed(batches(run)) if ticket.id in replay_ids(b)), None)
    return latest is not None and latest["status"] != "published"


def is_superseded_prediction(run: Run, ticket: Ticket) -> bool:
    source_id = str(((ticket.inputs or {}).get("predictions") or {}).get("source_ticket_id") or ticket.id)
    return any(b["status"] == "published" and source_id in {c["source_id"] for c in b["cohort"]} for b in batches(run))


def replay_item(run: Run, ticket_id: str) -> dict:
    for batch in reversed(batches(run)):
        for item in batch["cohort"]:
            if ticket_id in (item.get("inference_id"), item.get("evaluation_id")):
                return item
    return {}


def needs_expansion(item: dict) -> bool:
    return item["fraction"] > item.get("truncation_target", THRESHOLD) and not item.get("repetition", {}).get("dominated", False)


def active_attempt(run: Run, ticket_id: str) -> dict:
    batch = next((b for b in batches(run)
                  if b["status"] in {"running", "paused"} and ticket_id in replay_ids(b)), None)
    if not batch or not batch.get("reuse_tickets"):
        return {}
    for item in batch["cohort"]:
        for key in ("inference", "evaluation"):
            if item.get(f"{key}_id") == ticket_id:
                attempt = item.get(f"{key}_attempt")
                return attempt if isinstance(attempt, dict) else {}
    return {}


def active_revision(run: Run, ticket_id: str) -> str:
    attempt = active_attempt(run, ticket_id)
    if attempt:
        return str(attempt["revision"])
    # Legacy batches created dedicated replay tickets rather than reusing them.
    return next((str(b["id"]) for b in batches(run)
                 if b["status"] in {"running", "paused"} and not b.get("reuse_tickets")
                 and ticket_id in replay_ids(b)), "")


def progress_attempts(run: Run, ticket_id: str) -> list[dict]:
    """Display scopes survive publication without reactivating completed work."""
    from zevo.engine.run.measurement_storage import StoredBatch
    result = []
    for batch in batches(run):
        if isinstance(batch, StoredBatch):
            batch = batch.index
        for item in batch["cohort"]:
            for kind in ("inference", "evaluation"):
                if item.get(f"{kind}_id") != ticket_id:
                    continue
                attempt = item.get(f"{kind}_attempt") or {}
                if not attempt.get("revision") or not attempt.get("started_at"):
                    continue
                result.append({
                    "revision": attempt["revision"],
                    "started_at": attempt["started_at"],
                    "active_members": list(attempt.get("active_members", item.get("active_members", []))),
                })
    return sorted(result, key=lambda attempt: attempt["started_at"])


def restarts_workload(run: Run, ticket_id: str, resource_id: str) -> bool:
    attempt = active_attempt(run, ticket_id)
    return bool(resource_id and attempt.get("previous_resource_id") == resource_id)


def attempt_work_dir(run: Run, ticket_id: str, work_dir: str) -> str:
    attempt = active_attempt(run, ticket_id)
    return str(Path(work_dir) / "measurement-attempts" / attempt["revision"]) if attempt else work_dir


def _original_ticket_id(run: Run, ticket_id: str) -> str:
    # Follow legacy remeasure-* provenance without rewriting existing history.
    seen = set()
    while ticket_id not in seen:
        seen.add(ticket_id)
        source = next((c["source_id"] for b in reversed(batches(run)) if not b.get("reuse_tickets") for c in b["cohort"]
                       if c["inference_id"] == ticket_id and c["source_id"] != ticket_id), None)
        if not source:
            break
        ticket_id = source
    return ticket_id


def configuration_override(run: Run, ticket: Ticket, member_name: str) -> str:
    """Staged contracts are visible only to their own engine-created tickets."""
    for batch in reversed(batches(run)):
        if batch["lane"] != ticket.lane or batch["base_model"] != (ticket.payload or {}).get("base_model"):
            continue
        if ticket.id in replay_ids(batch) and (batch["status"] == "published" or
                (batch["status"] == "running" and (not batch.get("reuse_tickets") or active_attempt(run, ticket.id)))):
            item = next(c for c in batch["cohort"] if ticket.id in (c.get("inference_id"), c.get("evaluation_id")))
            retained = item.get("retained", {}).get(member_name)
            return retained["config_path"] if retained else batch["configs"].get(member_name, "")
        if batch["status"] == "published":
            return batch["configs"].get(member_name, "")
    return ""


def question_truncation(diagnostics: GenerationDiagnostics) -> dict[str, int | float]:
    rows = {r.row_index for r in diagnostics.records}
    limited = {r.row_index for r in diagnostics.records if r.finish_reason.strip().lower() == "length"}
    return {"questions": len(rows), "truncated_questions": len(limited),
            "fraction": len(limited) / len(rows)}


def enlarged_config(config: InferenceRunConfig, pins: dict) -> InferenceRunConfig:
    if "max_new_tokens" in (pins.get("decoding_config") or {}):
        raise ValueError("max_new_tokens is user-pinned; the pin must be revised first")
    body = config.model_dump(mode="json")
    old = config.measurement.max_new_tokens
    # Keep the already planned context/KV memory allocation unchanged. Raising
    # the context itself needs a new resource plan, not a guessed memory budget.
    context = (body["implementation_config"].get("llm_kwargs") or {}).get("max_model_len")
    if not isinstance(context, int) or isinstance(context, bool) or context <= 0:
        raise ValueError("no verified context headroom; a new context/resource plan is required")
    if old >= context:
        return config
    body["measurement"]["max_new_tokens"] = min(old * 2, context)
    return InferenceRunConfig.model_validate(body)


class StaleMeasurementBatch(RuntimeError):
    """A writer must re-read a revision rather than replace newer progress."""


def _store(run: Run, batch: Batch) -> None:
    from zevo.engine.run.measurement_storage import compact_history, store_batch
    compact_history(run)
    items = list((run.lifecycle or {}).get(KEY, []))
    current = next((b for b in items if b["id"] == batch["id"]), None)
    if current and current.get("storage_version", 0) != batch.get("storage_version", 0):
        raise StaleMeasurementBatch("measurement batch changed; reload before advancing")
    batch["storage_version"] = (current.get("storage_version", 0) if current else 0) + 1
    stored = store_batch(run, batch)
    items = [stored if b["id"] == batch["id"] else b for b in items]
    if not any(b["id"] == batch["id"] for b in items):
        items.append(stored)
    run.lifecycle = {**(run.lifecycle or {}), KEY: items}


async def _products(session: AsyncSession, ticket_id: str, role: str, run: Run | None = None) -> list[WorkProduct]:
    rows = list((await session.scalars(select(WorkProduct).where(
        WorkProduct.ticket_id == ticket_id, WorkProduct.role == role,
    ).order_by(WorkProduct.created_at.desc()))).all())
    previous = set(active_attempt(run, ticket_id).get("previous_product_ids", [])) if run else set()
    return [p for p in rows if p.id not in previous and not (p.meta or {}).get("diagnostic_only")]


async def evaluation_prediction(
    session: AsyncSession, run: Run, evaluation: Ticket, name: str,
    *, inputs: dict | None = None,
) -> WorkProduct | None:
    """Resolve the prediction actually bound to this evaluation, not an old attempt."""
    binding = ((evaluation.inputs if inputs is None else inputs) or {}).get("predictions") or {}
    source_id = str(binding.get("source_ticket_id") or "")
    source = await session.get(Ticket, source_id) if source_id else None
    if source is None:
        raise ValueError("evaluation prediction source is missing")
    item = replay_item(run, evaluation.id)
    frozen = item.get("evaluation_predictions", {})
    primary = _primary_member(run, evaluation)
    product_id = frozen.get(name)
    if name == primary and binding.get("work_product_id"):
        if product_id and product_id != binding["work_product_id"]:
            raise ValueError("evaluation prediction binding changed after scheduling")
        product_id = binding["work_product_id"]
    products = await _products(session, source_id, "predictions", run)
    if product_id:
        product = next((p for p in products if p.id == product_id), None)
        if product is None or (product.meta or {}).get("suite_member_name", _primary_member(run, source)) != name:
            raise ValueError(f"evaluation prediction binding is invalid for {name!r}")
        return product
    if frozen:
        raise ValueError(f"evaluation has no frozen prediction binding for {name!r}")
    # Legacy evaluations have no per-member snapshot. Never guess between
    # multiple attempts; primary work_product_id above remains authoritative.
    candidates = [p for p in products
                  if (p.meta or {}).get("suite_member_name", _primary_member(run, source)) == name]
    if len(candidates) > 1:
        raise ValueError(f"evaluation prediction provenance is ambiguous for {name!r}")
    return candidates[0] if candidates else None


def _suite(run: Run, lane: str) -> list[dict]:
    from zevo.engine.run.runner import _heldout_test_sets, _validation_sets
    return _heldout_test_sets(run) if lane == "held_out_test" else _validation_sets(run)


def _primary_member(run: Run, ticket: Ticket) -> str:
    names = [str(member["name"]) for member in _suite(run, ticket.lane)]
    name = str((ticket.payload or {}).get("test_set_name") or "")
    if ticket.lane != "held_out_test" and name.startswith("validation:"):
        name = name[len("validation:"):]
    return name if name in names else (names[0] if names else "")


def _generation_evidence(diagnostics_path: str, prediction_path: str | None,
                         config_path: str | None) -> dict:
    """Read immutable generation artifacts without occupying the event loop."""
    diagnostics = GenerationDiagnostics.model_validate_json(Path(diagnostics_path).read_text(encoding="utf-8"))
    evidence = question_truncation(diagnostics)
    records = [r.model_dump() for r in diagnostics.records]
    if config_path:
        evidence["truncation_target"] = calibration_policy(config_path)["max_truncation_percent"] / 100
    if prediction_path and config_path:
        try:
            config = load_inference_config(config_path)
            column = config.implementation_config.get("raw_output_column", "complete_prediction")
            outputs = prediction_outputs(prediction_path, records, column)
            evidence["repetition"] = repetition_evidence(records, outputs)
            evidence["max_new_tokens"] = config.measurement.max_new_tokens
            repeated = evidence["repetition"].get("repetitive_row_indices", [])
            sample_indices = list(dict.fromkeys([*repeated, *outputs]))[:1]
            if not sample_indices:
                with open(prediction_path, newline="", encoding="utf-8") as handle:
                    for index, row in enumerate(csv.DictReader(handle)):
                        outputs[index] = row[column]
                        sample_indices.append(index)
                        break
            evidence["examples"] = [{"row_index": index, "text": outputs[index]}
                                    for index in sample_indices if index in outputs]
            from hashlib import sha256
            digest = sha256()
            with open(prediction_path, "rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            evidence["predictions_sha256"] = digest.hexdigest()
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Missing/malformed raw outputs never justify an exemption.
    return evidence


async def _evidence(session: AsyncSession, run: Run, ticket: Ticket) -> dict[str, dict]:
    primary = _primary_member(run, ticket)
    evidence = {}
    diagnostics = await _products(session, ticket.id, "generation_diagnostics", run)
    predictions = await _products(session, ticket.id, "predictions", run)
    configs = await _products(session, ticket.id, "inference_config", run)
    for product in diagnostics:
        name = str((product.meta or {}).get("suite_member_name") or primary)
        if name not in evidence:
            pred = next((p for p in predictions if (p.meta or {}).get("suite_member_name", primary) == name), None)
            cfg = next((p for p in configs if (p.meta or {}).get("suite_member_name", primary) == name), None)
            evidence[name] = await asyncio.to_thread(_generation_evidence, product.path,
                                                     pred.path if pred else None, cfg.path if cfg else None)
            if "predictions_sha256" in evidence[name]:
                product.meta = {**(product.meta or {}), "truncation_analysis": evidence[name]}
    return evidence

async def _locked_run(session: AsyncSession, run_id: str) -> Run | None:
    return (await session.execute(select(Run).where(Run.id == run_id)
                                 .with_for_update().execution_options(populate_existing=True))).scalar_one_or_none()


async def _fail(session: AsyncSession, run: Run, batch: Batch, reason: str) -> None:
    batch["status"] = "failed"
    batch["error"] = reason
    _store(run, batch)
    # No partial scores/configs are promoted. Stop optimization rather than
    # silently proceeding with a known censored comparison or private signal.
    run.halted_reason = "Measurement budget revision could not complete; previous scores retained."
    live = list((await session.scalars(select(Ticket).where(
        Ticket.run_id == run.id, Ticket.status.notin_(TERMINAL),
    ))).all())
    if live or run.cancel_requested_at is not None:
        # Use the existing checkpoint-preservation stop path. Ticket cancellation
        # stops local runners; cancel_requested_at blocks further submissions and
        # protects resources until rescue completes, then the run is degraded.
        from zevo.contracts.cancel import CancelWeightsPolicy
        from zevo.engine.run.cancel_rescue import rescue_request_outcome
        now = datetime.now(timezone.utc)
        for ticket in live:
            ticket.status = "cancelled"
            ticket.error_message = run.halted_reason
        heartbeats = list((await session.scalars(select(HeartbeatRun).where(
            HeartbeatRun.ticket_id.in_([t.id for t in live]),
            HeartbeatRun.finished_at.is_(None),
        ))).all())
        for heartbeat in heartbeats:
            heartbeat.finished_at = now
            heartbeat.exit_code = 130
            heartbeat.error_message = run.halted_reason
        if run.cancel_requested_at is None:
            policy = CancelWeightsPolicy()
            run.cancel_requested_at = now
            run.cancel_policy = policy.model_dump(mode="json")
            run.cancel_outcome = rescue_request_outcome(policy, now)
        run.lifecycle = {**run.lifecycle, "rescue_terminal_status": "degraded"}
    else:
        run.status = "degraded"
        run.finished_at = datetime.now(timezone.utc)
    session.add(TicketNotice(ticket_id=batch["trigger_id"], severity="warning",
                             code="token_budget_remeasurement_failed", body=reason))
    await session.commit()
    if live:
        from zevo.engine.run.remote_jobs import cancel_run_remote_jobs
        try:
            await cancel_run_remote_jobs(session, live)
        except Exception:
            # The durable stop request must survive a transient SSH/provider
            # failure; checkpoint rescue and resource cleanup retry separately.
            logging.getLogger(__name__).exception("Could not stop remote work for failed remeasurement %s", batch["id"])


async def _start(session: AsyncSession, run: Run, trigger: Ticket, evidence: dict) -> bool:
    affected = [name for name, item in evidence.items() if needs_expansion(item)]
    model = str((trigger.payload or {}).get("base_model") or "")
    revision = {"id": uuid4().hex[:16], "status": "running", "lane": trigger.lane,
                "base_model": model, "trigger_id": trigger.id, "evidence": evidence,
                "configs": {}, "cohort": [], "affected": affected, "reuse_tickets": True}
    try:
        previous = [b for b in batches(run) if b["lane"] == trigger.lane and b["base_model"] == model]
        all_replays = set().union(*(replay_ids(b) for b in previous)) if previous else set()
        published_replays = set().union(*(replay_ids(b) for b in previous if b["status"] == "published")) if previous else set()
        candidates = list((await session.scalars(select(Ticket).where(
            Ticket.run_id == run.id, Ticket.agent_id == "inference",
            Ticket.lane == trigger.lane, Ticket.status.in_(SUCCESS),
        ).order_by(Ticket.updated_at, Ticket.created_at))).all())
        latest = {}
        for candidate in candidates:
            payload = candidate.payload or {}
            if payload.get("base_model") != model:
                continue
            if candidate.id in all_replays - published_replays:
                continue
            # Legacy one-member mirrors cannot represent a complete suite.
            if trigger.lane == "optimization" and payload.get("test_set_name") and candidate.id not in all_replays:
                continue
            latest[(payload.get("model_source"), candidate.iteration)] = candidate
        cohort = sorted(latest.values(), key=lambda t: ((t.payload or {}).get("model_source") != "base_model", t.iteration))
        baseline = next((t for t in cohort if (t.payload or {}).get("model_source") == "base_model"), None)
        if baseline is None or trigger.id not in {t.id for t in cohort}:
            raise ValueError("complete baseline/current inference cohort is unavailable")
        suite = _suite(run, trigger.lane)
        names = [str(item["name"]) for item in suite]
        if not names or set(evidence) != set(names):
            raise ValueError("complete per-question suite diagnostics are required")
        # Every published point for this lineage must be represented, including
        # checkpoints whose files may subsequently fail to resolve remotely.
        identities = {(int(t.iteration), "baseline" if (t.payload or {}).get("model_source") == "base_model" else "trained") for t in cohort}
        for row in run.history or []:
            if (isinstance(row, dict) and row.get("base_model") == model
                    and int(row["iteration"]) <= int(trigger.iteration)):
                if (int(row["iteration"]), row["source"]) not in identities:
                    raise ValueError("a previously compared checkpoint is missing from the replay cohort")
        products = await _products(session, baseline.id, "inference_config")
        changed = []
        for index, name in enumerate(names):
            # A retained baseline member may still use its old cap. New revisions
            # must start from the latest published cohort budget, not that exemption.
            path = next((b["configs"].get(name, "") for b in reversed(previous)
                         if b["status"] == "published"), "")
            if not path:
                product = next((p for p in products if (p.meta or {}).get("suite_member_name", _primary_member(run, baseline)) == name), None)
                if product is None:
                    raise ValueError(f"missing frozen baseline configuration for {name}")
                path = product.path
            config = load_inference_config(path)
            if name in affected:
                for candidate in cohort:
                    if "max_new_tokens" in ((candidate.payload or {}).get("configuration_pins", {}).get("decoding_config") or {}):
                        raise ValueError("max_new_tokens is user-pinned; update the pin before remeasurement")
                expanded = enlarged_config(config, {})
                if expanded.measurement.max_new_tokens > config.measurement.max_new_tokens:
                    changed.append(name)
                config = expanded
            destination = Path(path).parent / "budget-revisions" / revision["id"] / f"{index:03d}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
            revision["configs"][name] = str(destination)
        if not changed:
            session.add(TicketNotice(ticket_id=trigger.id, code="token_budget_ceiling", severity="info",
                                     body="Available token ceiling reached; continuing evaluation with the existing outputs."))
            await session.commit()
            return False
        affected = changed
        revision["affected"] = changed
        revision["expanded_members"] = changed
        cohort.sort(key=lambda t: t.id != trigger.id)
        revision["cohort"] = [{"source_id": t.id, "inference_id": _original_ticket_id(run, t.id),
                               "request_payload": deepcopy(t.payload), "request_inputs": deepcopy(t.inputs)} for t in cohort]
        await _plan_retention(session, run, revision, affected)
        _store(run, revision)
        session.add(TicketNotice(ticket_id=trigger.id, code="token_budget_remeasurement",
                                 severity="info", body="High question-level truncation detected. Replaying baseline and previous checkpoints under revised budgets, retaining benchmark scores with verified repetition exemptions; scores remain unchanged until the cohort completes."))
        await session.commit()
        return True
    except (ValueError, OSError) as exc:
        await _fail(session, run, revision, str(exc))
        return True


def _retention_evidence(evidence: dict) -> dict:
    """Examples are presentation; all measurement/provenance fields remain binding."""
    return {key: value for key, value in evidence.items() if key != "examples"}


def _retention_asset(role: str, asset: dict) -> dict:
    asset = deepcopy(asset)
    if role == "generation_diagnostics":
        meta = asset.get("meta", {})
        if isinstance(meta.get("truncation_analysis"), dict):
            meta["truncation_analysis"] = _retention_evidence(meta["truncation_analysis"])
    return asset


def _same_retained_score(previous: dict | None, current: dict | None) -> bool:
    if previous == current:
        return True
    if not previous or not current:
        return False
    # Permit score tolerance only for the same identified evaluation
    # and prediction artifact. Different evaluations must never be conflated.
    if not all(previous.get(key) for key in ("evaluation_ticket_id", "prediction_work_product_id")):
        return False
    if ({k: v for k, v in previous.items() if k != "score"}
        != {k: v for k, v in current.items() if k != "score"}):
        return False
    a, b = previous.get("score"), current.get("score")
    return (type(a) in (int, float) and type(b) in (int, float)
            and math.isfinite(a) and math.isfinite(b)
            and math.isclose(a, b, rel_tol=0, abs_tol=1e-3))


async def _plan_retention(session: AsyncSession, run: Run, batch: Batch, affected: list[str]) -> None:
    """Reuse unchanged predictions; reuse scores separately when available."""
    names = [str(member["name"]) for member in _suite(run, batch["lane"])]
    for item in batch["cohort"]:
        source = await session.get(Ticket, item["source_id"])
        evidence = await _evidence(session, run, source)
        kind = "baseline" if source.payload.get("model_source") == "base_model" else "trained"
        key = f"{kind}|{source.iteration}|{batch['base_model']}"
        prefix = "suite" if batch["lane"] == "held_out_test" else "validation_suite"
        scores = (run.holdout or {}).get(f"{prefix}_results", {}).get(key, {})
        previous = next((b for b in reversed(batches(run)) if source.id in replay_ids(b)), None)
        published = next((b for b in reversed(batches(run))
                          if b["status"] == "published" and b["lane"] == batch["lane"]
                          and b["base_model"] == batch["base_model"]
                          and source.id in replay_ids(b)), None)
        published_item = next((c for c in (published or {}).get("cohort", [])
                               if c.get("inference_id") == source.id), {})
        if previous and previous["status"] == "superseded" and any(
            c.get("inference_id") == source.id and c.get("inference_attempt") for c in previous["cohort"]
        ):
            # The previous budget trial produced new predictions but never
            # published scores. Existing affected-member scores describe the
            # old predictions, even when this member's budget now stays fixed.
            scores = {name: score for name, score in scores.items() if name not in affected}
        retained = {}
        for name in names:
            ev = evidence.get(name, {})
            exempt = name in affected and ev.get("repetition", {}).get("dominated") and name in scores
            assets = {}
            for role in ("predictions", "generation_diagnostics", "inference_config"):
                product = next((p for p in await _products(session, source.id, role)
                                if (p.meta or {}).get("suite_member_name", _primary_member(run, source)) == name), None)
                if product is None or not Path(product.path).is_file():
                    break
                assets[role] = {"path": product.path, "meta": deepcopy(product.meta)}
            if len(assets) != 3:
                continue
            try:
                unchanged = (inference_execution_contract(load_inference_config(assets["inference_config"]["path"]))
                             == inference_execution_contract(load_inference_config(batch["configs"][name])))
            except (OSError, ValueError):
                unchanged = False
            original = {"reason": "original_measurement", "evidence": deepcopy(ev),
                        "assets": deepcopy(assets), "config_path": assets["inference_config"]["path"]}
            if name in scores:
                original["score"] = deepcopy(scores[name])
            item.setdefault("originals", {}).setdefault(name, original)
            # A published checkpoint may legitimately retain a smaller budget
            # than the cohort (e.g. repetition). Unrelated later revisions must
            # carry that decision, with its exact artifacts and score, forward.
            prior = published_item.get("retained", {}).get(name, {})
            if name not in affected and prior and _same_retained_score(prior.get("score"), scores.get(name)):
                same_assets = all(_retention_asset(role, prior.get("assets", {}).get(role, {}))
                                  == _retention_asset(role, asset)
                                  for role, asset in assets.items())
                try:
                    same_budget = (inference_execution_contract(load_inference_config(published["configs"][name]))
                                   == inference_execution_contract(load_inference_config(batch["configs"][name])))
                except (OSError, ValueError, KeyError):
                    same_budget = False
                if (same_assets and same_budget
                    and _retention_evidence(prior.get("evidence", {})) == _retention_evidence(ev)):
                    retained[name] = {**deepcopy(prior), "evidence": deepcopy(ev),
                                      "assets": deepcopy(assets)}
                    if name in scores:
                        retained[name]["score"] = deepcopy(scores[name])
                    continue
            if name in batch.get("rejected_members", {}):
                retained[name] = deepcopy(item["originals"][name])
                retained[name]["reason"] = "ineffective_length_expansion"
                continue
            failed_trial = matching_rejected_trial(run, batch, item, name)
            if failed_trial and name in scores:
                retained[name] = {**deepcopy(original), "score": deepcopy(scores[name]),
                                  "reason": "previous_length_expansion_ineffective",
                                  "previous_trial": failed_trial}
                continue
            if unchanged or exempt:
                retained[name] = {"reason": "unchanged_configuration" if unchanged else "repetition_dominated_truncation",
                                  "evidence": ev, "assets": assets,
                                  "config_path": assets["inference_config"]["path"]}
                if name in scores:
                    retained[name]["score"] = deepcopy(scores[name])
        item["retained"] = retained
        _refresh_replay_plan(batch, item)


def _refresh_replay_plan(batch: Batch, item: dict) -> None:
    """Every member is either retained or scheduled; never silently drop one."""
    names = list(batch["configs"])
    item["active_members"] = [name for name in names if name not in item.get("retained", {})]
    item["retained_only"] = set(names) <= set(retained_scores(item))


def retained_scores(item: dict) -> dict:
    return {name: value for name, value in item.get("retained", {}).items() if "score" in value}


def evaluation_members(batch: Batch, item: dict) -> list[str]:
    return [name for name in batch["configs"] if name not in retained_scores(item)]


async def _begin_attempt(session: AsyncSession, run: Run, batch: Batch, item: dict,
                         ticket: Ticket, kind: str) -> None:
    from zevo.engine.run.runner import _latest_slurm_resource_request
    existing = item.get(f"{kind}_attempt")
    if existing:
        if existing.get("revision") != batch["id"]:
            raise ValueError("measurement attempt belongs to a different revision")
        return
    products = list((await session.scalars(select(WorkProduct).where(WorkProduct.ticket_id == ticket.id))).all())
    resource = await _latest_slurm_resource_request(session, ticket) if kind == "inference" else None
    item[f"{kind}_attempt"] = {
        "revision": batch["id"], "started_at": datetime.now(timezone.utc).isoformat(),
        "active_members": list(item.get("active_members", [])) if kind == "inference" else evaluation_members(batch, item),
        "previous_status": ticket.status,
        "previous_summary": ticket.summary, "previous_payload": deepcopy(ticket.payload),
        "previous_inputs": deepcopy(ticket.inputs),
        "previous_product_ids": [p.id for p in products],
        "previous_resource_id": resource.id if resource else "",
    }
    ticket.status = "queued"
    ticket.error_message = ""
    ticket.summary = f"Remeasurement attempt {batch['id']}"
    ticket.repair_attempts = 0
    ticket.repair_route = ""
    session.add(TicketNotice(ticket_id=ticket.id, code="token_budget_attempt", severity="info",
                             body=f"Starting measurement attempt {batch['id']}; previous artifacts and scores are retained."))
    _store(run, batch)


async def _new_inference(session: AsyncSession, run: Run, batch: Batch, item: dict) -> Ticket:
    if "active_members" in item:
        retained = set(item.get("retained", {}))
        active = set(item["active_members"])
        if retained & active or retained | active != set(batch["configs"]):
            raise ValueError("incomplete replay plan: every benchmark must be retained or scheduled")
    source = await session.get(Ticket, item["source_id"])
    payload = deepcopy(item.get("request_payload", source.payload))
    inputs = deepcopy(item.get("request_inputs", source.inputs) or {})
    ticket = await session.get(Ticket, item["inference_id"]) if batch.get("reuse_tickets") else None
    if ticket is not None:
        if item.get("inference_attempt"):
            return ticket
        await _begin_attempt(session, run, batch, item, ticket, "inference")
        ticket.payload, ticket.inputs = payload, inputs
    else:
        ticket = Ticket(id=item["inference_id"], run_id=run.id, agent_id="inference",
                    lane=batch["lane"], status="queued", input_format="typed",
                    iteration=source.iteration, payload=deepcopy(source.payload),
                    customization=deepcopy(source.customization or {}), inputs=deepcopy(source.inputs or {}),
                    summary="Remeasure checkpoint with the cohort's revised token budget")
        session.add(ticket)
    if item.get("retained") or (item.get("active_members") and batch.get("reuse_tickets")):
        primary = (item.get("active_members") or evaluation_members(batch, item))[0]
        member = next(m for m in _suite(run, ticket.lane) if m["name"] == primary)
        payload = deepcopy(ticket.payload)
        payload.update(test_set_name=primary if ticket.lane == "held_out_test" else "validation:" + primary,
                       scoring_set=member.get("public") or payload.get("scoring_set", ""), sample_submission=member["sample_submission"])
        pins = deepcopy(payload.get("configuration_pins") or {})
        if member.get("inference_query"):
            pins["inference_config"] = {**pins.get("inference_config", {}),
                                        "inference_query": member["inference_query"]}
        payload["configuration_pins"] = pins
        ticket.payload = payload
        if member.get("inference_data_profile"):
            ticket.inputs = {**ticket.inputs, "inference_data_profile": {
                "artifact_role": "inference_data_profile", "path": member["inference_data_profile"],
            }}
    await session.flush()
    for name, retained in item.get("retained", {}).items():
        for role, asset in retained["assets"].items():
            session.add(WorkProduct(ticket_id=ticket.id, role=role, path=asset["path"],
                meta={**asset["meta"], "suite_member_name": name, "suite_primary": name == primary}))
    if item.get("retained") and not item.get("active_members"):
        ticket.status = "succeeded"  # Only missing scores need work; no GPU replay.

    await session.commit()
    return ticket


async def _enqueue(session: AsyncSession, ticket: Ticket, *, revision: str) -> None:
    from zevo.engine.run.wakeup import queue_wakeup
    await queue_wakeup(session, agent_id=ticket.agent_id, ticket_id=ticket.id,
                       source="handoff", reason="token budget cohort remeasurement",
                       payload={"measurement_revision": revision})


async def _scores(session: AsyncSession, ticket: Ticket, suite: list[dict], run: Run | None = None) -> dict[str, dict]:
    products = await _products(session, ticket.id, "metrics", run)
    components = {}
    for product in products:
        meta = product.meta or {}
        name = str(meta.get("suite_member_name") or "")
        if not name and len(suite) == 1:
            name = str(suite[0]["name"])
        if name in {str(s["name"]) for s in suite} and name not in components:
            score = meta.get("score")
            if not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score):
                raise ValueError("remeasurement returned a non-finite/missing component score")
            specification = next(s for s in suite if s["name"] == name)
            components[name] = {"score": float(score), "metric": specification.get("metric", ""),
                                "metric_direction": specification.get("metric_direction", "max"),
                                "evaluation_ticket_id": ticket.id}
    if set(components) != {str(s["name"]) for s in suite}:
        raise ValueError("remeasurement did not produce the complete evaluation suite")
    return components


async def _publish(session: AsyncSession, run: Run, batch: Batch) -> None:
    from zevo.engine.run.runner import _record_validation_score, _record_holdout_score
    suite = _suite(run, batch["lane"])
    split = "test" if batch["lane"] == "held_out_test" else "validation"
    old_events = []
    # Do expensive file verification before taking any publication row lock.
    # The advancement advisory lock still serializes this revision's workers.
    suite = deepcopy(suite)
    contract = deepcopy((run.holdout or {}).get("evaluation_contract"))
    version = batch.get("storage_version", 0)
    await session.commit()
    prepared = []
    ticket_versions = {}
    for item in batch["cohort"]:
        if item.get("retained_only"):
            continue
        inference = await session.get(Ticket, item["inference_id"])
        evaluation = await session.get(Ticket, item["evaluation_id"])
        for ticket in (inference, evaluation):
            if ticket is None or ticket.status not in SUCCESS:
                raise StaleMeasurementBatch("publication ticket is no longer successful")
            ticket_versions[ticket.id] = ticket.updated_at
        retained = retained_scores(item)
        components = await _scores(session, evaluation, [m for m in suite if m["name"] not in retained], run)
        for name, component in components.items():
            product = await evaluation_prediction(session, run, evaluation, name)
            if product is None or not Path(product.path).is_file():
                raise ValueError(f"remeasurement prediction is missing for {name!r}")
            actual = InferenceRunConfig.model_validate((product.meta or {}).get("configuration"))
            config_path = item.get("retained", {}).get(name, {}).get("config_path") or batch["configs"][name]
            if inference_execution_contract(actual) != inference_execution_contract(load_inference_config(config_path)):
                raise ValueError(f"remeasurement prediction configuration mismatch for {name!r}")
            component["prediction_work_product_id"] = product.id
        components.update({name: deepcopy(value["score"]) for name, value in retained.items()})
        prepared.append((item, inference, evaluation, retained, components))
    # A single snapshot covers the shared suite, not one snapshot per member
    # per checkpoint. End the read transaction before hashing large files, and
    # keep the event loop available for other deliveries while hashing.
    await session.commit()
    from zevo.engine.method.evaluation_identity import snapshot_test_contract
    current_contract = (await asyncio.to_thread(snapshot_test_contract, suite)
                        if split == "test" and contract else None)
    run = await _locked_run(session, run.id)
    if run is None:
        raise StaleMeasurementBatch("Run removed during publication verification")
    current = next((b for b in (run.lifecycle or {}).get(KEY, [])
                    if b["id"] == batch["id"]), None)
    if (run.status not in {"planning", "running"} or run.cancel_requested_at is not None
            or not current or current.get("status") != "running"
            or current.get("storage_version", 0) != version
            or _suite(run, batch["lane"]) != suite
            or (run.holdout or {}).get("evaluation_contract") != contract):
        raise StaleMeasurementBatch("publication inputs changed during verification")
    if ticket_versions:
        tickets = (await session.scalars(select(Ticket).where(
            Ticket.id.in_(ticket_versions)).order_by(Ticket.id).with_for_update()
            .execution_options(populate_existing=True))).all()
        if (len(tickets) != len(ticket_versions) or any(
                t.status not in SUCCESS or t.updated_at != ticket_versions[t.id] for t in tickets)):
            raise StaleMeasurementBatch("publication ticket changed during verification")
    batch["previous_history"] = deepcopy(run.history or [])
    # Only the final score replacement is atomic; no whole-suite hashing here.
    for item, inference, evaluation, retained, components in prepared:
        source = "baseline" if (inference.payload or {}).get("model_source") == "base_model" else "trained"
        # Archive superseded points outside the live ScoreEvent series. Every
        # existing consumer therefore sees exactly one coherent revision.
        events = list((await session.scalars(select(ScoreEvent).where(
            ScoreEvent.run_id == run.id, ScoreEvent.split == split,
            ScoreEvent.iteration == inference.iteration, ScoreEvent.source == source,
        ))).all())
        for event in events:
            old_events.append({"id": event.id, "iteration": event.iteration, "source": event.source,
                               "split": split, "score": event.score, "metric_name": event.metric_name,
                               "extras": event.extras, "notes": event.notes, "ts": event.ts.isoformat()})
            await session.delete(event)
        holdout = deepcopy(run.holdout or {})
        key = f"{source}|{inference.iteration}|{batch['base_model']}"
        prefix = "suite" if split == "test" else "validation_suite"
        holdout[f"{prefix}_recorded"] = [k for k in holdout.get(f"{prefix}_recorded", []) if k != key]
        holdout.setdefault(f"{prefix}_results", {}).pop(key, None)
        run.holdout = holdout
        if split == "validation":
            await _record_validation_score(session, run, evaluation,
                sum(c["score"] for c in components.values()) / len(components),
                components=components, commit=False)
            holdout = deepcopy(run.holdout or {})
            holdout.setdefault("validation_suite_results", {})[key] = components
            holdout.setdefault("validation_suite_recorded", []).append(key)
            run.holdout = holdout
        else:
            for name, component in components.items():
                await _record_holdout_score(session, run, evaluation, component["score"], member_name=name,
                                            retained_component=component if name in retained else None, commit=False,
                                            verified_test_contract=(contract, current_contract))
        current_events = (await session.scalars(select(ScoreEvent).where(
            ScoreEvent.run_id == run.id, ScoreEvent.split == split,
            ScoreEvent.iteration == inference.iteration, ScoreEvent.source == source,
        ))).all()
        for event in current_events:
            event.extras = {**(event.extras or {}), "measurement_revision": batch["id"],
                            "repetition_exemptions": {n: {"reason": v["reason"], "evidence": v["evidence"]}
                                for n, v in retained.items() if v["reason"] == "repetition_dominated_truncation"},
                            "reused_members": {n: v["reason"] for n, v in item.get("retained", {}).items()}}
    batch["previous_score_events"] = old_events
    batch["status"] = "published"
    batch["handoff_pending"] = True
    _store(run, batch)
    await session.commit()


async def _handoff(session: AsyncSession, run: Run, batch: Batch) -> None:
    from zevo.engine.run.runner import _spawn_holdout_infer, _maybe_wake_supervisor, _clear_deferred_evaluations
    item = next(c for c in batch["cohort"] if c["source_id"] == batch["trigger_id"])
    inference = await session.get(Ticket, item["inference_id"])
    evaluation = await session.get(Ticket, item["evaluation_id"]) if item.get("evaluation_id") else None
    if evaluation is None:
        ids = [v.get("score", {}).get("evaluation_ticket_id") for v in item.get("retained", {}).values()]
        evaluation = await session.get(Ticket, next((v for v in ids if v), ""))
    if batch["lane"] != "held_out_test" and evaluation is not None:
        await _spawn_holdout_infer(session, run, inference)
        await _clear_deferred_evaluations(session, run.id)
        await _maybe_wake_supervisor(
            session, evaluation, completion_key=f"remeasurement:{batch['id']}",
        )
    run = await _locked_run(session, run.id)
    batch["handoff_pending"] = False
    _store(run, batch)
    await session.commit()


async def advance(session: AsyncSession, run_id: str, *, lane: str | None = None) -> None:
    """Recover each measurement lane independently, including paused cohorts."""
    if lane is None:
        for current_lane in ("optimization", "held_out_test"):
            await advance(session, run_id, lane=current_lane)
        return
    async with _advancement_lock(session, run_id) as acquired:
        if acquired:
            await _advance_locked(session, run_id, lane=lane)


async def _advance_locked(session: AsyncSession, run_id: str, *, lane: str) -> None:
    from zevo.engine.run.runner import _spawn_validation_eval, _spawn_holdout_eval
    run = await _locked_run(session, run_id)
    if run is None or run.status not in {"planning", "running"} or run.cancel_requested_at is not None:
        return
    # Also run after handoff: a concurrent wake may become deferred just after
    # publication. Periodic recovery must release it without another publish.
    await _release_waiting_inference(session, run, lane)
    run = await _locked_run(session, run.id)
    batch = deepcopy(pending(run, lane))
    if batch and batch["status"] == "paused":
        return  # Maintenance pauses advancement, not the cohort's loop barrier.
    if not batch:
        for completed in batches(run):
            if completed["lane"] == lane and completed.get("handoff_pending"):
                await _handoff(session, run, deepcopy(completed))
        return
    await session.commit()  # Release the Run lock before diagnostics/file reads.
    try:
        for item in batch["cohort"]:
            if item.get("retained_only"):
                continue
            inference = await session.get(Ticket, item["inference_id"], populate_existing=True)
            if inference is None or (batch.get("reuse_tickets") and not item.get("inference_attempt")):
                inference = await _new_inference(session, run, batch, item)
            if inference.status not in TERMINAL:
                if inference.status == "queued":
                    await _enqueue(session, inference, revision=batch["id"])
                return
            if inference.status not in SUCCESS:
                raise ValueError(f"checkpoint replay failed: {inference.id}; previous scores retained")
            evidence = await _evidence(session, run, inference)
            if set(evidence) != set(batch["configs"]):
                raise ValueError("checkpoint replay lacks complete question-level diagnostics")
            # Settle the triggering checkpoint's budget before historical replay.
            # History is measured at that frozen budget, even when still truncated.
            expandable = []
            if item["source_id"] == batch["trigger_id"] and not batch.get("budget_finalized"):
                _record_budget_progress(batch, inference.id, evidence,
                                        floor=settled_budget_floor(run, batch))
                for name, ev in evidence.items():
                    if name in batch.get("stalled_members", {}) or name in batch.get("rejected_members", {}):
                        continue
                    if name in item.get("retained", {}) or not needs_expansion(ev):
                        continue
                    config = load_inference_config(batch["configs"][name])
                    if enlarged_config(config, {}).measurement.max_new_tokens > config.measurement.max_new_tokens:
                        expandable.append(name)
                    else:
                        batch.setdefault("ceiling_evidence", {})[name] = ev
                rejected = {
                    name: ("repetition_dominated" if ev.get("repetition", {}).get("dominated")
                           else "no_improvement" if name in batch.get("stalled_members", {})
                           else "token_ceiling")
                    for name, ev in evidence.items()
                    if name in batch.get("affected", []) and name not in batch.get("rejected_members", {})
                    and ev["fraction"] > ev.get("truncation_target", THRESHOLD)
                    and (ev.get("repetition", {}).get("dominated")
                         or name in batch.get("stalled_members", {})
                         or (name in batch.get("ceiling_evidence", {}) and not any(
                             p["member"] == name and p["meaningful_improvement"]
                             for p in batch.get("budget_progress", []))))
                }
                if rejected:
                    await _restore_ineffective(session, run, batch, item, rejected, evidence)
                    expandable = [name for name in expandable if name not in rejected]
                if not expandable:
                    batch["budget_finalized"] = True
                    record_generation_report(run, inference, evidence, batch=batch)
                    _store(run, batch)
                    await session.commit()
            if expandable:
                batch["status"] = "superseded"
                _store(run, batch)
                # The next plan must start from the attempted budgets while
                # selecting the same original cohort, not partial replay rows.
                return await _retry(session, run, batch, evidence, expandable)
            item["measurement_evidence"] = deepcopy(evidence)
            record_generation_report(run, inference, evidence, batch=batch)
            _store(run, batch)
            await session.commit()
            if item.get("retained_only"):
                continue
            evaluation = await session.get(Ticket, item["evaluation_id"], populate_existing=True) if item.get("evaluation_id") else None
            if evaluation is None or (batch.get("reuse_tickets") and not item.get("evaluation_attempt")):
                name = evaluation_members(batch, item)[0]
                item["evaluation_id"] = f"{item['inference_id']}-eval"
                _store(run, batch)
                products = await _products(session, inference.id, "predictions", run)
                bindings = {}
                for member in evaluation_members(batch, item):
                    candidates = [p for p in products if (p.meta or {}).get(
                        "suite_member_name", _primary_member(run, inference)) == member]
                    if len(candidates) != 1:
                        raise ValueError(f"checkpoint replay lacks unambiguous predictions for {member!r}")
                    bindings[member] = candidates[0].id
                item["evaluation_predictions"] = bindings
                primary = next(p for p in products if p.id == bindings[name])
                kwargs = dict(enqueue=False, predictions_product=primary, ticket_id=item["evaluation_id"],
                              reuse_source_ticket=bool(batch.get("reuse_tickets")))
                if batch["lane"] == "held_out_test":
                    evaluation = await _spawn_holdout_eval(session, run, inference, test_set_name=name, **kwargs)
                else:
                    evaluation = await _spawn_validation_eval(session, run, inference, member_name=name, **kwargs)
                if evaluation is None:
                    raise ValueError("could not create deterministic cohort evaluation")
                item["evaluation_id"] = evaluation.id
                if batch.get("reuse_tickets"):
                    await _begin_attempt(session, run, batch, item, evaluation, "evaluation")
                    # A partial replay can change the primary member. Preserve the
                    # old payload in the attempt, then bind this attempt's scorer.
                    from zevo.contracts.tickets import validate_stored_payload
                    member = next(m for m in _suite(run, batch["lane"]) if m["name"] == name)
                    evaluation.payload = validate_stored_payload(
                        agent_id="evaluation", input_format="typed", payload={
                            "test_set_name": name if batch["lane"] == "held_out_test" else "validation:" + name,
                            "scoring_set": member["test_set" if batch["lane"] == "held_out_test" else "validation_set"],
                            "metric": member["metric"],
                            "evaluation_config": ({"prediction_column": member["prediction_column"]}
                                                  if member.get("prediction_column") else {}),
                            "evaluation_script": member.get("evaluation_script") or "",
                            "evaluator_sha256": member.get("evaluator_sha256") or "",
                            "answer_fields": list(member.get("answer_fields") or []),
                            "sample_submission": member["sample_submission"],
                            "code_execution_adapter": member.get("code_execution_adapter") or "",
                        })
                    evaluation.inputs = {**(evaluation.inputs or {}), "predictions": {
                        "source_ticket_id": inference.id, "artifact_role": "predictions",
                        "work_product_id": primary.id, "path": primary.path,
                    }}
                _store(run, batch)
                await session.commit()
            if evaluation.status not in TERMINAL:
                if evaluation.status == "queued":
                    await _enqueue(session, evaluation, revision=batch["id"])
                return
            if evaluation.status not in SUCCESS:
                raise ValueError(f"cohort evaluation failed: {evaluation.id}; previous scores retained")
        await _publish(session, run, batch)
        await _handoff(session, run, batch)
    except (StaleMeasurementBatch, LifecycleConflict):
        await session.rollback()
        return  # The periodic reconciler retries from the committed revision.
    except (ValueError, OSError) as exc:
        await session.rollback()
        run = await _locked_run(session, run_id)
        if batch["status"] == "published":
            raise  # promotion committed; retry only the durable handoff
        await _fail(session, run, batch, str(exc))


def settled_budget_floor(run: Run, batch: Batch) -> int:
    """Largest token allowance already published for this model in any lane.

    Output length is a property of the model, not of the lane measuring it. A
    checkpoint whose Validation cohort settled at 512 tokens cannot be scored
    on Test at 128 just because the Test lane's smaller starting budget showed
    a flat truncation curve: below the settled floor the stall rule says
    nothing about futility, only that the doublings have not yet reached the
    answer length the other lane already measured.
    """
    floor = 0
    for other in batches(run):
        if other["status"] != "published" or other["base_model"] != batch["base_model"]:
            continue
        for record in other.get("budget_progress", []):
            floor = max(floor, int(record.get("max_new_tokens") or 0))
    return floor


def _record_budget_progress(batch: Batch, inference_id: str, evidence: dict, *, floor: int = 0) -> None:
    """Count actual budget increases once, independently for each benchmark.

    A member stalls after NO_IMPROVEMENT_LIMIT doublings without a meaningful
    truncation drop, but never while its allowance is still below `floor`, the
    budget another lane already settled for the same model.
    """
    if batch.get("progress_inference_id") == inference_id:
        return
    streaks = batch.setdefault("no_improvement_streaks", {})
    history = batch.setdefault("budget_progress", [])
    for name in batch.get("expanded_members", []):
        previous = batch["evidence"][name]["fraction"]
        current = evidence[name]["fraction"]
        relative_drop = (previous - current) / previous if previous > 0 else 0.0
        improved = relative_drop >= MIN_RELATIVE_TRUNCATION_DROP or math.isclose(
            relative_drop, MIN_RELATIVE_TRUNCATION_DROP, rel_tol=1e-9, abs_tol=1e-12)
        streaks[name] = 0 if improved else streaks.get(name, 0) + 1
        config = load_inference_config(batch["configs"][name])
        below_floor = config.measurement.max_new_tokens < floor
        record = {"member": name, "inference_id": inference_id, "revision": batch.get("id", ""),
                  "max_new_tokens": config.measurement.max_new_tokens,
                  "previous_fraction": previous, "fraction": current,
                  "relative_drop": relative_drop, "meaningful_improvement": improved,
                  "no_improvement_streak": streaks[name],
                  "settled_budget_floor": floor, "below_settled_floor": below_floor}
        history.append(record)
        if streaks[name] >= NO_IMPROVEMENT_LIMIT and not below_floor:
            batch.setdefault("stalled_members", {})[name] = record
    batch["progress_inference_id"] = inference_id


async def _retry(session: AsyncSession, run: Run, batch: Batch, evidence: dict, expandable: list[str]) -> None:
    # Each retry strictly increases a budget within its verified context ceiling.
    # Historical checkpoints are not launched until the current budget settles.
    new = deepcopy(batch)
    new.update(id=uuid4().hex[:16], status="running", evidence=evidence, configs={},
               expanded_members=expandable, budget_finalized=False)
    new.pop("progress_inference_id", None)
    for index, (name, path) in enumerate(batch["configs"].items()):
        config = load_inference_config(path)
        if name in expandable:
            config = enlarged_config(config, {})
        destination = Path(path).parent / new["id"] / f"{index:03d}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
        new["configs"][name] = str(destination)
    new["cohort"] = [{**{k: deepcopy(c[k]) for k in ("request_payload", "request_inputs", "originals") if k in c},
        "source_id": c["source_id"], "inference_id": (
        c["inference_id"] if new.get("reuse_tickets") else f"remeasure-{new['id']}-{i:03d}"
    )} for i, c in enumerate(batch["cohort"])]
    affected = sorted(set(batch.get("affected", [])) | {n for n, e in evidence.items() if needs_expansion(e)})
    new["affected"] = affected
    await _plan_retention(session, run, new, affected)
    _store(run, new)
    await session.commit()


async def intercept_completion(session: AsyncSession, ticket: Ticket) -> bool:
    run = await _locked_run(session, ticket.run_id)
    if run is None or run.status not in {"planning", "running"} or run.cancel_requested_at is not None:
        return False
    if is_replay(run, ticket):
        await session.commit()
        await advance(session, run.id, lane=ticket.lane)
        await session.refresh(ticket)
        return True
    if pending(run, ticket.lane):
        return True
    # Delayed duplicate callbacks for old predictions must not restore stale
    # scores after a revision was published.
    if is_superseded_prediction(run, ticket):
        return True
    if ticket.agent_id != "inference" or ticket.status not in SUCCESS or (ticket.payload or {}).get("model_source") != "checkpoint":
        return False
    evidence = await _evidence(session, run, ticket)
    record_generation_report(run, ticket, evidence)
    if not any(needs_expansion(item) for item in evidence.values()):
        await session.commit()  # Persist repetition evidence even when no replay is needed.
        return False
    if not await _start(session, run, ticket, evidence):
        return False
    await advance(session, run.id, lane=ticket.lane)
    await session.refresh(ticket)
    return True


async def reconcile(session: AsyncSession) -> int:
    runs = list((await session.scalars(select(Run).where(Run.status.in_(("planning", "running"))))).all())
    count = 0
    for run in runs:
        if pending(run) or any(b.get("handoff_pending") for b in batches(run)):
            await advance(session, run.id)
            count += 1
    return count


def validation_generation_reports(run: Run) -> list[dict]:
    """Explicit one-way boundary: held-out observations never reach training."""
    return deepcopy([report for report in (run.lifecycle or {}).get("generation_reports", [])
                     if report.get("lane") == "optimization"])


def _replay_request_identity(run: Run, lane: str, item: dict) -> tuple[dict, dict]:
    """Remove only primary-member bindings verified against the frozen suite.

    A replay may choose another primary member for the same multi-member
    ticket. The per-member execution contract is compared separately; model,
    script, device and any unrecognized overrides must still match exactly.
    """
    inputs = deepcopy(item.get("request_inputs") or {})
    payload = deepcopy(item.get("request_payload") or {})
    primary = str(payload.get("test_set_name") or "")
    if lane != "held_out_test" and primary.startswith("validation:"):
        primary = primary[len("validation:"):]
    member = next((m for m in _suite(run, lane) if m["name"] == primary), None)
    if not member:
        return inputs, payload
    payload.pop("test_set_name", None)
    for field, expected in (("scoring_set", member.get("public")),
                            ("sample_submission", member.get("sample_submission"))):
        if expected and payload.get(field) == expected:
            payload.pop(field)
    pins = payload.get("configuration_pins", {})
    inference_pins = pins.get("inference_config", {})
    if member.get("inference_query") and inference_pins.get("inference_query") == member["inference_query"]:
        inference_pins.pop("inference_query")
    if not inference_pins:
        pins.pop("inference_config", None)
    if not pins:
        payload.pop("configuration_pins", None)
    profile = inputs.get("inference_data_profile", {})
    if (member.get("inference_data_profile")
            and profile.get("path") == member["inference_data_profile"]
            and profile.get("artifact_role") == "inference_data_profile"
            and set(profile) <= {"path", "artifact_role", "source_ticket_id", "work_product_id"}):
        inputs.pop("inference_data_profile")
    return inputs, payload


def matching_rejected_trial(run: Run, batch: Batch, item: dict, name: str) -> dict:
    """Only reuse a failed trial for the exact source, inputs and execution contract."""
    if name not in batch.get("affected", []):
        return {}
    try:
        contract = inference_execution_contract(load_inference_config(batch["configs"][name]))
    except (OSError, ValueError, KeyError):
        return {}
    for previous in reversed(batches(run)):
        if previous["id"] == batch["id"] or previous["status"] != "published":
            continue
        if previous["lane"] != batch["lane"] or previous["base_model"] != batch["base_model"]:
            continue
        trial = previous.get("rejected_trials", {}).get(name, {})
        if not trial and name in previous.get("rejected_members", {}):
            # Legacy revisions restored the original config, but kept the
            # attempted token budget in their rejection evidence. This engine
            # changes only that budget; reconstruct the exact trial contract.
            origin = next((i for i in previous.get("cohort", [])
                           if i["source_id"] == previous.get("trigger_id")), {})
            ev = previous.get("rejected_evidence", {}).get(name, {})
            tokens = ev.get("max_new_tokens")
            if not origin or not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
                continue
            try:
                config = load_inference_config(previous["configs"][name])
                config.measurement.max_new_tokens = tokens
            except (OSError, ValueError, KeyError):
                continue
            trial = {"source_id": origin["source_id"],
                     "request_inputs": origin.get("request_inputs"),
                     "request_payload": origin.get("request_payload"),
                     "contract": inference_execution_contract(config),
                     "reason": previous["rejected_members"][name], "evidence": ev}
        if (trial.get("source_id") == item["source_id"]
                and _replay_request_identity(run, batch["lane"], trial)
                    == _replay_request_identity(run, batch["lane"], item)
                and trial.get("contract") == contract):
            return {"revision": previous["id"], "reason": trial["reason"],
                    "evidence": deepcopy(trial["evidence"])}
    return {}


def has_generation_report(run: Run, ticket: Ticket) -> bool:
    """Check availability without loading configs or copying diagnostic samples."""
    from zevo.engine.run.measurement_storage import StoredBatch
    batch = next((b for b in reversed(batches(run)) if ticket.id in replay_ids(b)), None)
    if isinstance(batch, StoredBatch):
        batch = batch.index
    if batch is not None:
        item = next(i for i in batch.get("cohort", [])
                    if ticket.id in (i.get("inference_id"), i.get("evaluation_id")))
        return any(not item.get("retained", {}).get(name) for name in batch.get("configs", {}))
    return any(report.get("ticket_id") == ticket.id and any(
        item.get("status") not in {"retained", "skipped"}
        and not report.get("retained_original", {}).get(name)
        for name, item in report.get("benchmarks", {}).items())
        for report in (run.lifecycle or {}).get("generation_reports", []))



def generation_report_for_ticket(run: Run, ticket: Ticket, revision: str | None = None) -> dict:
    """Project current per-member state without presenting an old report as live."""
    old = next((deepcopy(v) for v in (run.lifecycle or {}).get("generation_reports", [])
                if v["ticket_id"] == ticket.id), {})
    batch = next((b for b in reversed(batches(run)) if ticket.id in replay_ids(b)
                  and (revision is None or b["id"] == revision)), None)
    if not batch:
        return old if revision is None or old.get("revision", "") == revision else {}
    if revision is not None and old.get("revision") != batch["id"]:
        old = {}
    item = next(i for i in batch["cohort"] if ticket.id in
                (i.get("inference_id"), i.get("evaluation_id")))
    members = {}
    for name, path in batch.get("configs", {}).items():
        retained = item.get("retained", {}).get(name)
        current = item.get("measurement_evidence", {}).get(name)
        previous = item.get("originals", {}).get(name, {}).get("evidence", {})
        if old.get("revision") != batch["id"]:
            previous = old.get("benchmarks", {}).get(name, previous)
        status = "waiting"
        reason = ""
        if retained:
            status, reason = "retained", retained.get("reason", "")
            previous = retained.get("previous_trial", {}).get("evidence", retained.get("evidence", previous))
            if item["source_id"] == batch.get("trigger_id") and name in batch.get("rejected_evidence", {}):
                previous = batch["rejected_evidence"][name]
        elif current:
            status = "completed"
        elif batch["status"] == "published":
            status = "completed"
        elif batch["status"] in {"failed", "superseded"}:
            status = batch["status"]
        elif batch["status"] == "paused":
            status = "paused"
        elif item.get("inference_attempt"):
            status = "failed" if ticket.status in {"failed", "cancelled"} else "running"
        try:
            tokens = load_inference_config(path).measurement.max_new_tokens
        except (OSError, ValueError):
            tokens = None
        evidence = deepcopy(current if current and not retained else previous)
        members[name] = {**evidence, "status": status, "reason": reason,
                         "evidence_scope": "current" if current and not retained else "previous",
                         "previous": deepcopy(previous),
                         "current": deepcopy(current or {}),
                         "planned_max_new_tokens": tokens}
    return {"ticket_id": ticket.id, "lane": ticket.lane, "revision": batch["id"],
            "benchmarks": members, "batch_status": batch["status"]}


def _complete_saved_example(evidence: dict, products: list[WorkProduct]) -> None:
    """Recover one complete response only from the exact saved predictions."""
    import hashlib
    samples = evidence.get("examples") or []
    if samples and isinstance(samples[0].get("text"), str):
        evidence["examples"] = samples[:1]
        return
    digest = evidence.get("predictions_sha256")
    if not digest:
        return
    parents = {Path(p.path).parent for p in products
               if p.role == "generation_diagnostics"
               and (p.meta or {}).get("truncation_analysis", {}).get("predictions_sha256") == digest}
    paths = {p.path for p in products if p.role == "predictions" and Path(p.path).parent in parents}
    index = samples[0].get("row_index") if samples else 0
    if type(index) is not int or index < 0:
        return
    for path in paths:
        try:
            with open(path, "rb") as handle:
                actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest:
                continue
            configs = {p.path for p in products if p.role == "inference_config"
                       and Path(p.path).parent == Path(path).parent}
            if len(configs) != 1:
                continue
            config = load_inference_config(next(iter(configs)))
            column = config.implementation_config.get("raw_output_column", "complete_prediction")
            csv.field_size_limit(1 << 30)
            with open(path, newline="", encoding="utf-8") as handle:
                for row_index, row in enumerate(csv.DictReader(handle)):
                    if row_index == index:
                        if isinstance(row.get(column), str):
                            evidence["examples"] = [{"row_index": index, "text": row[column]}]
                        return
        except (OSError, ValueError, KeyError, TypeError, csv.Error):
            continue


async def load_generation_report(
    session: AsyncSession, run: Run, ticket: Ticket, revision: str | None = None,
) -> dict:
    import asyncio
    report = await _load_generation_report_statistics(session, run, ticket, revision)
    evidence = [ev for name, member in report.get("benchmarks", {}).items()
                if member.get("status") not in {"retained", "skipped"}
                and not report.get("retained_original", {}).get(name)
                for ev in (member.get("previous", {}), member.get("current", {}))
                if isinstance(ev, dict) and ev.get("predictions_sha256")
                and not any(isinstance(sample.get("text"), str) for sample in (ev.get("examples") or [])[:1])]
    if not evidence:
        return report
    batch = next((b for b in batches(run) if b.get("id") == report.get("revision")), {})
    item = next((i for i in batch.get("cohort", [])
                 if ticket.id in (i.get("inference_id"), i.get("evaluation_id"))), {})
    inference_id = item.get("inference_id") or ticket.id
    products = list((await session.scalars(select(WorkProduct).where(
        WorkProduct.ticket_id == inference_id,
        WorkProduct.role.in_(["predictions", "generation_diagnostics", "inference_config"]),
    ))).all())
    # Report views read files off the API event loop; timeline projections do not.
    def fill():
        for ev in evidence:
            _complete_saved_example(ev, products)
    await asyncio.to_thread(fill)
    return report


async def _load_generation_report_statistics(
    session: AsyncSession, run: Run, ticket: Ticket, revision: str | None = None,
) -> dict:
    """Read legacy statistics without changing history or scanning artifact files.

    Old published cohorts predate measurement_evidence. Recover only diagnostics
    in the selected revision's directory, alongside its bound evaluation input.
    Never use the latest product for a ticket reused across revisions.
    """
    report = generation_report_for_ticket(run, ticket, revision=revision)
    selected = report.get("revision")
    if not selected:
        return report
    batch = next((b for b in batches(run) if b["id"] == selected), None)
    if not batch or batch.get("status") != "published":
        return report
    item = next((i for i in batch.get("cohort", [])
                 if ticket.id in (i.get("inference_id"), i.get("evaluation_id"))), {})
    missing = {name for name, ev in report.get("benchmarks", {}).items()
               if ev.get("status") == "completed" and not ev.get("current")}
    if not missing or not item.get("evaluation_predictions"):
        return report
    products = list((await session.scalars(select(WorkProduct).where(
        WorkProduct.ticket_id == item["inference_id"],
        WorkProduct.role.in_(["generation_diagnostics", "predictions"]),
    ).order_by(WorkProduct.created_at.desc()))).all())
    by_id = {p.id: p for p in products}
    for name in missing:
        prediction = by_id.get(item["evaluation_predictions"].get(name))
        if prediction is None or prediction.role != "predictions":
            continue
        candidates = []
        for product in products:
            meta = product.meta or {}
            parts = Path(product.path).parts
            if (product.role != "generation_diagnostics"
                    or meta.get("suite_member_name") != name
                    or meta.get("diagnostic_only")
                    or not any(parts[j:j + 2] == ("measurement-attempts", selected)
                               for j in range(len(parts) - 1))
                    or Path(product.path).parent != Path(prediction.path).parent):
                continue
            evidence = meta.get("truncation_analysis")
            if isinstance(evidence, dict) and evidence.get("fraction") is not None:
                candidates.append(evidence)
        # Duplicated retained pointers may refer to the same immutable evidence;
        # conflicting snapshots are ambiguous and must remain unavailable.
        if not candidates or any(ev != candidates[0] for ev in candidates[1:]):
            continue
        evidence = deepcopy(candidates[0])
        report["benchmarks"][name].update(
            evidence, current=evidence, evidence_scope="current",
        )
    return report


def record_generation_report(run: Run, ticket: Ticket, evidence: dict, *, batch: dict | None = None) -> None:
    problematic = deepcopy(evidence)
    trigger = batch and ticket.id == batch.get("trigger_id")
    if trigger:
        problematic.update(deepcopy(batch.get("rejected_evidence", {})))
    if not problematic and not batch:
        return
    report = {"ticket_id": ticket.id, "iteration": ticket.iteration, "lane": ticket.lane,
              "benchmarks": problematic, "revision": (batch or {}).get("id", ""),
              "budget_trials": deepcopy((batch or {}).get("budget_progress", [])),
              "retained_original": deepcopy(batch.get("rejected_members", {})) if trigger else {},
              "diagnosis": "Observed generation truncation/repetition; not proof of a training defect.",
              "next_step": "Check prompt alignment, training conversation boundaries and stop behavior using Validation evidence."}
    reports = deepcopy((run.lifecycle or {}).get("generation_reports", []))
    reports = [v for v in reports if v["ticket_id"] != ticket.id]
    reports.append(report)
    run.lifecycle = {**(run.lifecycle or {}), "generation_reports": reports}


async def _restore_ineffective(session: AsyncSession, run: Run, batch: Batch, trigger_item: dict,
                               rejected: dict, evidence: dict) -> None:
    """Restore original predictions per member; never replay history for a futile trial."""
    for name in rejected:
        for item in batch["cohort"]:
            original = item.get("originals", {}).get(name)
            if not original or len(original.get("assets", {})) != 3:
                raise ValueError(f"cannot restore original measurement for {name!r}")
        batch.setdefault("rejected_trials", {})[name] = {
            "source_id": trigger_item["source_id"],
            "request_inputs": deepcopy(trigger_item.get("request_inputs")),
            "request_payload": deepcopy(trigger_item.get("request_payload")),
            "contract": inference_execution_contract(load_inference_config(batch["configs"][name])),
            "reason": rejected[name], "evidence": deepcopy(evidence[name]),
        }
        batch["configs"][name] = trigger_item["originals"][name]["config_path"]
    batch.setdefault("rejected_members", {}).update(rejected)
    batch.setdefault("rejected_evidence", {}).update({name: deepcopy(evidence[name]) for name in rejected})
    for item in batch["cohort"]:
        for name, reason in rejected.items():
            original = deepcopy(item["originals"][name])
            original["reason"] = "ineffective_length_expansion"
            item.setdefault("retained", {})[name] = original
            item["active_members"] = [n for n in item.get("active_members", []) if n != name]
            if item is trigger_item:
                # Archive trials, then expose new references to the original files
                # inside this attempt so all downstream provenance stays exact.
                for role, asset in original["assets"].items():
                    for product in await _products(session, item["inference_id"], role, run):
                        if (product.meta or {}).get("suite_member_name") == name:
                            product.meta = {**(product.meta or {}), "diagnostic_only": True}
                    session.add(WorkProduct(ticket_id=item["inference_id"], role=role,
                        path=asset["path"], meta={**asset["meta"], "suite_member_name": name,
                            "restored_original": True, "measurement_revision": batch["id"]}))
        _refresh_replay_plan(batch, item)
    await session.flush()
    _store(run, batch)
