"""Read-only metadata for timeline stages, without run history or diagnostic samples."""
from types import SimpleNamespace

from sqlalchemy import cast, column, func, literal, select
from sqlalchemy.dialects.postgresql import JSONB

from zevo.db import Run

ADAPTIVE_KEYS = (
    "adaptive_validation_contracts", "adaptive_training_requests", "adaptive_checkpoints",
    "adaptive_training_reports", "adaptive_checkpoint_failures",
)


def _array(source, name, project):
    # Missing and JSON-null legacy branches both represent an empty collection.
    source = func.coalesce(func.nullif(source, cast(literal("null"), JSONB)), cast(literal("[]"), JSONB))
    items = func.jsonb_array_elements(source).table_valued(column("value", JSONB)).alias(name)
    return select(func.coalesce(func.jsonb_agg(project(items.c.value), type_=JSONB), cast(literal("[]"), JSONB))).select_from(items).correlate(Run).scalar_subquery()


def _object(source, name, project):
    source = func.coalesce(func.nullif(source, cast(literal("null"), JSONB)), cast(literal("{}"), JSONB))
    items = func.jsonb_each(source).table_valued(column("key"), column("value", JSONB)).alias(name)
    return select(func.coalesce(func.jsonb_object_agg(items.c.key, project(items.c.value), type_=JSONB), cast(literal("{}"), JSONB))).select_from(items).correlate(Run).scalar_subquery()


def _fields(value, *keys):
    return func.jsonb_build_object(*[part for key in keys for part in (key, value[key])], type_=JSONB)


def timeline_columns(dialect, agent_id):
    columns = [Run.id, Run.supervisor_ticket_id]
    if agent_id == "train":
        columns += [Run.lifecycle[k].label("lc_" + k) for k in ADAPTIVE_KEYS]
    if agent_id not in {"inference", "evaluation"}:
        return columns
    if dialect == "postgresql":
        # Availability only needs retained/not-retained, never previous trial evidence.
        def truthy(value):
            return value.not_in([cast(literal(v), JSONB) for v in ('null', 'false', '0', '""', '[]', '{}')])
        def cohort(value):
            return _fields(value, "inference_id", "evaluation_id", "inference_attempt", "evaluation_attempt", "active_members").op("||")(
                func.jsonb_build_object("retained", _object(value["retained"], "retained_member", truthy), type_=JSONB))
        batches = _array(Run.lifecycle["token_budget_remeasurements"], "batch", lambda value:
            _fields(value, "id", "status", "configs").op("||")(
                func.jsonb_build_object("cohort", _array(value["cohort"], "cohort", cohort), type_=JSONB)))
        reports = _array(Run.lifecycle["generation_reports"], "report", lambda value:
            _fields(value, "ticket_id", "retained_original").op("||")(
                func.jsonb_build_object("benchmarks", _object(value["benchmarks"], "benchmark",
                    lambda member: _fields(member, "status")), type_=JSONB)))
        columns += [batches.label("lc_token_budget_remeasurements"), reports.label("lc_generation_reports")]
        if agent_id == "inference":
            columns += [_array(Run.holdout[k], k, lambda value: _fields(value, "name")).label("ho_" + k)
                        for k in ("validation_sets", "test_sets")]
    else:
        columns += [Run.lifecycle[k].label("lc_" + k) for k in ("token_budget_remeasurements", "generation_reports")]
        if agent_id == "inference":
            columns += [Run.holdout[k].label("ho_" + k) for k in ("validation_sets", "test_sets")]
    if agent_id == "inference":
        columns += [Run.holdout[k].label("ho_" + k) for k in ("validation_set", "test_set")]
    return columns


async def timeline_run(db, ticket):
    if not ticket.run_id:
        return None
    row = (await db.execute(select(*timeline_columns(db.bind.dialect.name, ticket.agent_id))
                           .where(Run.id == ticket.run_id))).mappings().one_or_none()
    if row is None:
        return None
    # Not an ORM entity: these partial fields must never be persisted.
    return SimpleNamespace(id=row["id"], supervisor_ticket_id=row["supervisor_ticket_id"],
        lifecycle={key[3:]: value for key, value in row.items() if key.startswith("lc_") and value is not None},
        holdout={key[3:]: value for key, value in row.items() if key.startswith("ho_") and value is not None})
