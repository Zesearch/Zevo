"""Small, read-only Run projections for detail pages; never persist these objects."""
from types import SimpleNamespace
from sqlalchemy import func, cast, column, select
from sqlalchemy.dialects.postgresql import JSONPATH, JSONB
from zevo.db import Run

LIFECYCLE_KEYS = (
    'terminal_outcome', 'finalization', 'model_save_policy', 'rescue_terminal_status',
    'adaptive_mid_training_evaluation', 'cancelled_ticket_replacements',
    'user_requested_stage_cancellations', 'abandoned_experiment_tickets',
)
HOLDOUT_KEYS = ('validation_source', 'eval_source', 'validation_sets', 'test_sets',
                'validation_set', 'test_set')


def detail_columns(dialect):
    omitted = {'lifecycle', 'holdout', 'input_snapshot'}
    columns = [c for c in Run.__table__.c if c.name not in omitted]
    columns += [Run.lifecycle[k].label('_lc_' + k) for k in LIFECYCLE_KEYS]
    columns += [Run.holdout[k].label('_ho_' + k) for k in HOLDOUT_KEYS]
    if dialect == 'postgresql':
        # Cohorts contain large before/after evidence. The overview only needs
        # the ticket identities, not those samples or the generation reports.
        batch = func.jsonb_array_elements(Run.lifecycle['token_budget_remeasurements']).table_valued(column('value', JSONB)).alias('measurement_batch')
        member = func.jsonb_array_elements(batch.c.value['cohort']).table_valued(column('value', JSONB)).alias('measurement_member')
        member_keys = ('inference_id', 'evaluation_id', 'active_members', 'inference_attempt', 'evaluation_attempt')
        members = select(func.jsonb_agg(func.jsonb_build_object(*[
            part for key in member_keys for part in (key, member.c.value[key])
        ]))).select_from(member).correlate(batch).scalar_subquery()
        compact_batches = select(func.jsonb_agg(func.jsonb_build_object(
            'id', batch.c.value['id'], 'status', batch.c.value['status'],
            'reuse_tickets', batch.c.value['reuse_tickets'], 'cohort', members,
        ), type_=JSONB)).select_from(batch).correlate(Run).scalar_subquery()
        columns += [compact_batches.label('_lc_token_budget_remeasurements'),
                    func.jsonb_path_query_array(Run.lifecycle,
                        cast('$.adaptive_validation_contracts.keyvalue().key', JSONPATH),
                        type_=JSONB).label('_adaptive_ids')]

    else:
        # SQLite is used for local installations and contract tests.
        columns += [Run.lifecycle[k].label('_lc_' + k) for k in
                    ('token_budget_remeasurements', 'adaptive_validation_contracts')]
    return columns


def detail_run(row):
    values = dict(row)
    lifecycle = {k[4:]: values.pop(k) for k in list(values) if k.startswith('_lc_')}
    holdout = {k[4:]: values.pop(k) for k in list(values) if k.startswith('_ho_')}
    if '_adaptive_ids' in values:
        lifecycle['adaptive_validation_contracts'] = {id: True for id in (values.pop('_adaptive_ids') or [])}
    values.update(lifecycle={k: v for k, v in lifecycle.items() if v is not None},
                  holdout={k: v for k, v in holdout.items() if v is not None})
    return SimpleNamespace(**values)
