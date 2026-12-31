"""Small database-only evidence for the Iterations panel; no filesystem probes."""
from sqlalchemy import select
from zevo.db import WorkProduct, Ticket

META_KEYS = (
    'dataset_name', 'training_rows', 'base_model', 'training_method',
    'configuration', 'checkpoint_kind', 'suite_member_name', 'test_set_name',
    'n_rows', 'question_rows', 'n_rows_out', 'diagnostic_only', 'scoring_set',
)


TRAIN_PARAMETERS = (
    'num_epochs', 'batch_size', 'effective_batch_size', 'gradient_accumulation_steps',
    'learning_rate', 'max_seq_len', 'optimizer', 'lr_scheduler_type', 'warmup_ratio',
    'weight_decay', 'precision', 'world_size', 'lora_r', 'lora_alpha', 'lora_dropout',
)


def parameter_summary(config):
    """Same breadth-first lookup as the panel, excluding embedded recipes/logs."""
    queue = [config] if isinstance(config, dict) else []
    out = {}
    for current in queue:
        for key in TRAIN_PARAMETERS:
            if key not in out and current.get(key) is not None and current[key] != '':
                out[key] = current[key]
        queue.extend(value for value in current.values() if isinstance(value, dict))
    return out


async def iteration_artifact_summaries(db, run_id: str, *, include_heldout: bool):
    # Project only fields rendered by this panel. In particular do not fetch
    # whole WorkProduct metadata (audit trails) or whole Ticket payloads.
    stmt = select(
        WorkProduct.id, WorkProduct.ticket_id, WorkProduct.role,
        WorkProduct.path, WorkProduct.created_at,
        *(WorkProduct.meta[key].label(key) for key in META_KEYS),
        WorkProduct.meta['data_recipe']['dataset_name'].label('recipe_name'),
    ).join(Ticket, WorkProduct.ticket_id == Ticket.id).where(
        Ticket.run_id == run_id,
        WorkProduct.role.in_(['training_dataset', 'checkpoint', 'predictions', 'scoring_questions']),
        Ticket.payload['mid_training_checkpoint']['ticket_id'].as_string().is_(None),
    ).order_by(WorkProduct.created_at.desc(), WorkProduct.id.desc())
    if not include_heldout:
        stmt = stmt.where(Ticket.lane != 'held_out_test')
    rows = (await db.execute(stmt)).mappings().all()
    out, seen = [], set()
    for row in rows:
        meta = {key: row[key] for key in META_KEYS if row[key] is not None}
        if not meta.get('dataset_name') and row['recipe_name']:
            meta['dataset_name'] = row['recipe_name']
        if 'configuration' in meta:
            meta['configuration'] = parameter_summary(meta['configuration'])
        role = row['role']
        if role == 'predictions' and meta.get('diagnostic_only'):
            continue
        identity = ''
        if role in {'predictions', 'scoring_questions'}:
            identity = str(meta.get('suite_member_name') or meta.get('test_set_name')
                           or meta.get('scoring_set') or row['path'] or row['id'])
            for prefix in ('validation:', 'test:'):
                identity = identity.removeprefix(prefix)
        elif role == 'checkpoint':
            # Keep the newest final and newest intermediate, matching UI fallback.
            identity = 'intermediate' if meta.get('checkpoint_kind') == 'intermediate' else 'final'
        key = (row['ticket_id'], role, identity.strip())
        if key in seen:
            continue
        seen.add(key)
        out.append(dict(
            id=row['id'], ticket_id=row['ticket_id'], role=role, path=row['path'],
            local_path='', exists=None, availability='unchecked', size_bytes=0,
            meta=meta, created_at=row['created_at'].isoformat() if row['created_at'] else '',
        ))
    return out
