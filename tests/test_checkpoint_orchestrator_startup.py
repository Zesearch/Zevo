"""A checkpoint startup is distinct from the supervisor's previous success."""
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db import Agent, AgentWakeupRequest, Base, HeartbeatRun, Run, Ticket, TicketNotice
from zevo.engine.run.adaptive_training import checkpoint_orchestration_history, wake_checkpoint_orchestrator
from zevo.engine.run.input_validation import report_input_failure
from zevo.engine.run.runner import _build_input
from zevo.engine.run.supervisor import supervisor_input_signature
from zevo.engine.run.supervisor_handoff import obsolete_checkpoint_wakeup


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    async with async_sessionmaker(engine, expire_on_commit=False)() as session:
        session.add(Agent(id='orchestrator', name='Orchestrator', title='Orchestrator', identity_path=''))
        session.add(Run(id='r', metric='accuracy', status='running', gpu_provider='cluster', num_gpus=4,
            generation_backend='vllm', gpu_allocation_mode='per_run', supervisor_ticket_id='orch', lifecycle={
                'adaptive_checkpoints': {'new': {'request': {'ticket_id': 'train', 'step': 1468, 'planned_steps': 2447}}},
                'adaptive_training_requests': {'new': {'ticket_id': 'train', 'step': 1468, 'status': 'pending'}},
            }))
        session.add(Ticket(id='train', run_id='r', agent_id='train', status='waiting_external'))
        session.add(Ticket(id='orch', run_id='r', agent_id='orchestrator', status='succeeded', payload={
            'mode': 'full_pipeline', 'task_objective': 'Improve accuracy', 'agent_objective': 'Improve accuracy',
            'user_request': {'task_objective': 'Improve accuracy', 'metric': 'accuracy', 'metric_direction': 'max',
                'training_method': '', 'dataset': '', 'base_model': '', 'test_set': '', 'test_sample_submission': '', 'constraints': []},
            'history': [], 'budget': {'max_cost_usd': 0, 'spent_usd': 0, 'remaining_usd': 0},
        }))
        await session.commit()
        yield session
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['inference', 'evaluation', 'repair_inference', 'repair_evaluation', 'decision'])
@pytest.mark.parametrize('status', ['queued', 'running'])
async def test_same_work_not_requeued_when_child_or_version_changes(db, phase, status):
    run = await db.get(Run, 'r')
    await wake_checkpoint_orchestrator(db, run, 'new', phase)
    original = (await wakes(db))[0]
    original.status = status
    child = Ticket(id='new-child', run_id='r', agent_id='inference', status='queued')
    db.add(child)
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', phase, child)
    assert len(await wakes(db)) == 1
    # A genuinely different checkpoint must not be suppressed by this work.
    run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': {
        **run.lifecycle['adaptive_checkpoints'],
        'next': {'request': {'ticket_id': 'train', 'step': 2000}},
    }}
    await db.commit()
    if status == 'running':
        await wake_checkpoint_orchestrator(db, run, 'next', phase)
        assert len(await wakes(db)) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize('agent', ['inference', 'evaluation'])
async def test_queued_handoff_becomes_obsolete_only_after_child_release(db, agent):
    run, supervisor = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    child = Ticket(id='child', run_id='r', agent_id=agent, status='queued')
    notice = TicketNotice(ticket_id='child', code='ticket.awaiting_supervisor_completion', body='Awaiting handoff')
    db.add_all([child, notice])
    run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': {'new': {
        'request': {'ticket_id': 'train'}, f'{agent}_ticket_id': 'child',
    }}}
    wake = AgentWakeupRequest(agent_id='orchestrator', ticket_id='orch', source='on_demand',
        payload={'adaptive_checkpoint_request_id': 'new', 'adaptive_checkpoint_phase': agent})
    db.add(wake)
    await db.commit()
    assert not await obsolete_checkpoint_wakeup(db, wake, supervisor)
    notice.code = 'ticket.supervisor_handoff_released'
    await db.commit()
    assert await obsolete_checkpoint_wakeup(db, wake, supervisor)
    child.status = 'failed'
    wake.payload = {**wake.payload, 'adaptive_checkpoint_phase': 'repair_' + agent}
    await db.commit()
    assert not await obsolete_checkpoint_wakeup(db, wake, supervisor)
    child.status = 'running'
    await db.commit()
    assert await obsolete_checkpoint_wakeup(db, wake, supervisor)


@pytest.mark.asyncio
async def test_completed_decision_skipped_but_explicit_instruction_preserved(db):
    run, supervisor = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    wake = AgentWakeupRequest(agent_id='orchestrator', ticket_id='orch', source='on_demand',
                             payload={'adaptive_training_request_id': 'new'})
    assert not await obsolete_checkpoint_wakeup(db, wake, supervisor)
    run.lifecycle = {**run.lifecycle, 'adaptive_training_requests': {'new': {'status': 'decided'}}}
    await db.commit()
    assert await obsolete_checkpoint_wakeup(db, wake, supervisor)
    wake.payload = {**wake.payload, 'run_instruction_id': 'user-request'}
    assert not await obsolete_checkpoint_wakeup(db, wake, supervisor)


@pytest.mark.asyncio
@pytest.mark.parametrize('cached', [None, {'gpu_provider': 'cloud', 'num_gpus': 1, 'generation_backend': 'hf'}])
async def test_invocation_rebuilds_current_configuration_and_checkpoint_trigger(db, cached):
    run, ticket = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    payload = {**ticket.payload, 'trigger': {'type': 'ticket_completed', 'ticket_id': 'old'}}
    if cached:
        payload['runtime'] = cached
    inp = await _build_input(agent_id='orchestrator', ticket=ticket, payload=payload, inputs={}, work_dir='',
        generation_backend=run.generation_backend, run=run, session=db,
        activation_payload={'adaptive_checkpoint_request_id': 'new', 'adaptive_checkpoint_phase': 'inference'})
    assert (inp.runtime.gpu_provider, inp.runtime.num_gpus, inp.runtime.generation_backend,
            inp.runtime.gpu_allocation_mode) == ('cluster', 4, 'vllm', 'per_run')
    assert inp.trigger.type == 'checkpoint_ready' and inp.trigger.ticket_id == 'train'
    assert inp.runtime.adaptive_checkpoints[0]['step'] == 1468
    assert inp.user_request.task_objective == payload['user_request']['task_objective']
    assert 'runtime' not in ticket.payload  # Invocation does not rewrite historical inputs.


@pytest.mark.asyncio
@pytest.mark.parametrize('source,activation,expected', [
    ('assignment', {}, 'run_created'),
    ('handoff', {'orchestration_trigger': {'type': 'ticket_completed', 'ticket_id': 'current'}}, 'ticket_completed'),
    ('on_demand', {}, 'on_demand'),
])
async def test_non_checkpoint_wakes_do_not_reuse_an_old_completion(db, source, activation, expected):
    run, ticket = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    inp = await _build_input(agent_id='orchestrator', ticket=ticket,
        payload={**ticket.payload, 'trigger': {'type': 'ticket_completed', 'ticket_id': 'stale'}}, inputs={},
        work_dir='', generation_backend='vllm', run=run, session=db,
        activation_source=source, activation_payload=activation)
    assert inp.trigger.type == expected and inp.trigger.ticket_id != 'stale'


async def wakes(db):
    return list((await db.scalars(select(AgentWakeupRequest).order_by(AgentWakeupRequest.created_at))).all())


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['inference', 'evaluation', 'decision'])
async def test_failed_start_is_visible_and_only_corrected_input_can_retry(db, phase):
    run, ticket = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    await wake_checkpoint_orchestrator(db, run, 'new', phase)
    first = (await wakes(db))[0]
    await report_input_failure(db, ticket, run, 'Invalid input before agent startup')
    first.status = 'failed'
    await db.commit()
    assert ticket.status == 'failed'  # Previous succeeded cannot hide a new failure.
    assert len((await db.scalars(select(TicketNotice))).all()) == 1
    await wake_checkpoint_orchestrator(db, run, 'new', phase)
    assert len(await wakes(db)) == 1
    run.num_gpus = 2
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', phase)
    second = (await wakes(db))[-1]
    assert second.id != first.id and second.status == 'queued'
    assert second.payload['supervisor_input_signature'] != first.payload['supervisor_input_signature']
    for state in ['queued', 'running']:
        second.status = state
        await db.commit()
        await wake_checkpoint_orchestrator(db, run, 'new', phase)
        assert len(await wakes(db)) == 2
    assert ticket.repair_attempts == 0  # These failures never ran an Agent repair.


@pytest.mark.asyncio
async def test_repeated_corrections_cannot_bypass_twenty_failure_ceiling(db):
    run, ticket = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    for attempt in range(20):
        run.num_gpus = attempt + 1
        await db.commit()
        await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
        rows = await wakes(db)
        assert len(rows) == attempt + 1
        rows[-1].status = 'failed'
        await db.commit()
    run.num_gpus = 30
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    assert len(await wakes(db)) == 20


@pytest.mark.asyncio
async def test_changing_a_cached_runtime_does_not_bypass_unchanged_input_guard(db):
    run, ticket = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    signature = supervisor_input_signature(run, ticket, {})
    ticket.payload = {**ticket.payload, 'runtime': {'num_gpus': 99}, 'trigger': {'type': 'run_created'}}
    assert supervisor_input_signature(run, ticket, {}) == signature


@pytest.mark.asyncio
async def test_startup_history_keeps_failures_separate_from_previous_and_later_success(db):
    run, train = await db.get(Run, 'r'), await db.get(Ticket, 'train')
    now = datetime.now(timezone.utc)
    previous = HeartbeatRun(id='old', ticket_id='orch', agent_id='orchestrator', driver='test', model='test',
        started_at=now - timedelta(minutes=10), finished_at=now - timedelta(minutes=9), exit_code=0,
        resolved_config={'mid_training': {'request_id': 'old', 'train_ticket_id': 'train', 'step': 735}})
    first = AgentWakeupRequest(id='failed', agent_id='orchestrator', ticket_id='orch', source='on_demand',
        status='failed', reason='Input validation failed', created_at=now,
        payload={'adaptive_checkpoint_request_id': 'new', 'adaptive_checkpoint_phase': 'inference'})
    db.add_all([previous, first])
    await db.commit()
    history = await checkpoint_orchestration_history(db, run, train)
    assert len(history) == 1 and history[0]['heartbeat_id'] == ''
    assert history[0]['error'] == 'Input validation failed' and history[0]['step'] == 1468
    db.add(AgentWakeupRequest(id='retry', agent_id='orchestrator', ticket_id='orch', source='on_demand',
        status='completed', heartbeat_run_id='new-hb', created_at=now + timedelta(minutes=1), payload=dict(first.payload)))
    db.add(HeartbeatRun(id='new-hb', ticket_id='orch', agent_id='orchestrator', driver='test', model='test',
        started_at=now + timedelta(minutes=2), finished_at=now + timedelta(minutes=3), exit_code=0,
        resolved_config={'mid_training': {'request_id': 'new', 'train_ticket_id': 'train', 'step': 1468, 'phase': 'inference'}}))
    await db.commit()
    history = await checkpoint_orchestration_history(db, run, train)
    assert [item['heartbeat_id'] for item in history] == ['', 'new-hb']
    assert history[0]['status'] == 'failed'


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['queued', 'running', 'completed', 'failed'])
async def test_legacy_decision_without_new_phase_token_is_not_duplicated(db, status):
    run = await db.get(Run, 'r')
    db.add(AgentWakeupRequest(agent_id='orchestrator', ticket_id='orch', source='on_demand', status=status,
        payload={'adaptive_training_request_id': 'new'}))
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', 'decision')
    assert len(await wakes(db)) == 1


@pytest.mark.asyncio
async def test_completed_notification_without_child_recovers_once_and_is_bounded(db):
    run = await db.get(Run, 'r')
    for attempt in range(3):
        await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
        rows = await wakes(db)
        assert len(rows) == attempt + 1
        await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
        assert len(await wakes(db)) == attempt + 1
        rows[-1].status = 'completed'
        await db.commit()
        db.expire_all()  # Recovery must not depend on the prior process's state.
        run = await db.get(Run, 'r')
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    assert len(await wakes(db)) == 3
    orch = await db.get(Ticket, 'orch')
    assert orch.status == 'failed' and orch.repair_route == 'terminal'
    assert len((await db.scalars(select(TicketNotice).where(
        TicketNotice.code == 'supervisor.handoff_unfulfilled'))).all()) == 1


@pytest.mark.asyncio
async def test_existing_child_prevents_repeated_completed_handoff(db):
    run = await db.get(Run, 'r')
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    (await wakes(db))[0].status = 'completed'
    db.add(Ticket(id='infer', run_id='r', agent_id='inference', status='queued'))
    stage = {**run.lifecycle['adaptive_checkpoints']['new'], 'inference_ticket_id': 'infer'}
    run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': {'new': stage}}
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    assert len(await wakes(db)) == 1


@pytest.mark.asyncio
async def test_result_requires_real_handoff_and_allows_real_dependency(db):
    from zevo.contracts.orchestrator import SupervisorAction
    from zevo.engine.run.supervisor_handoff import outcome_error
    run, orch = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    wait = SupervisorAction(ticket_id='orch', action='wait', summary='Training is still running')
    assert 'Unfulfilled checkpoint handoff' in await outcome_error(db, orch, wait)
    emit = wait.model_copy(update={'action': 'emit_ticket', 'child_ticket_id': 'missing'})
    assert 'existing optimization child' in await outcome_error(db, orch, emit)
    db.add(Ticket(id='infer', run_id='r', agent_id='inference', status='running'))
    stage = {**run.lifecycle['adaptive_checkpoints']['new'], 'inference_ticket_id': 'infer'}
    run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': {'new': stage}}
    await db.commit()
    assert await outcome_error(db, orch, wait) == ''
    (await db.get(Ticket, 'infer')).status = 'succeeded'
    await db.commit()
    assert 'evaluation' in await outcome_error(db, orch, wait)
    db.add(Ticket(id='eval', run_id='r', agent_id='evaluation', status='succeeded'))
    stage = {**stage, 'evaluation_ticket_id': 'eval', 'metrics_delivered': True}
    run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': {'new': stage}}
    await db.commit()
    assert 'decision' in await outcome_error(db, orch, wait)
    run.lifecycle = {**run.lifecycle, 'adaptive_training_requests': {'new': {'status': 'decided'}}}
    await db.commit()
    assert await outcome_error(db, orch, wait) == ''


@pytest.mark.asyncio
async def test_measurement_gate_allows_wait_despite_pending_checkpoint(db):
    from zevo.contracts.orchestrator import SupervisorAction
    from zevo.engine.run.supervisor_handoff import outcome_error
    run, orch = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    run.lifecycle = {**run.lifecycle, 'token_budget_remeasurements': [{'lane': 'optimization', 'status': 'running'}]}
    await db.commit()
    assert await outcome_error(db, orch, SupervisorAction(ticket_id='orch', action='wait', summary='Wait for revision')) == ''


@pytest.mark.asyncio
async def test_ordinary_child_handoff_requires_emit_and_terminal_actions_require_commit(db):
    from zevo.contracts.orchestrator import SupervisorAction
    from zevo.engine.run.supervisor_handoff import outcome_error, WAIT_CODE
    run, orch = await db.get(Run, 'r'), await db.get(Ticket, 'orch')
    run.lifecycle = {}
    db.add(Ticket(id='data', run_id='r', agent_id='data', status='queued'))
    db.add(TicketNotice(ticket_id='data', code=WAIT_CODE, severity='info', body='Pending supervisor'))
    await db.commit()
    wait = SupervisorAction(ticket_id='orch', action='wait', summary='Waiting')
    assert 'emit that child' in await outcome_error(db, orch, wait)
    emit = SupervisorAction(ticket_id='orch', action='emit_ticket', child_ticket_id='data')
    assert await outcome_error(db, orch, emit) == ''
    for action in ['mark_done', 'mark_failed']:
        assert 'committed' in await outcome_error(db, orch, SupervisorAction(ticket_id='orch', action=action))
    run.status = 'success'
    await db.commit()
    assert await outcome_error(db, orch, SupervisorAction(ticket_id='orch', action='mark_done')) == ''


@pytest.mark.asyncio
async def test_decided_request_keeps_its_startup_history(db):
    run, train = await db.get(Run, 'r'), await db.get(Ticket, 'train')
    db.add(AgentWakeupRequest(agent_id='orchestrator', ticket_id='orch', source='on_demand', status='failed',
        payload={'adaptive_training_request_id': 'new'}, reason='Startup rejected'))
    run.lifecycle = {**run.lifecycle, 'adaptive_training_requests': {'new': {
        'ticket_id': 'train', 'step': 1468, 'status': 'decided'}}}
    await db.commit()
    history = await checkpoint_orchestration_history(db, run, train)
    assert len(history) == 1 and history[0]['phase'] == 'decision'


@pytest.mark.asyncio
async def test_measurement_gate_defers_and_releases_exactly_one_new_wake(db, monkeypatch):
    from sqlalchemy.ext.asyncio import async_sessionmaker
    from zevo.engine.run.scheduler import wakeup_daemon as daemon
    from zevo.engine.run.runner import run_ticket
    monkeypatch.setattr(daemon, 'get_session_factory', lambda: async_sessionmaker(db.bind, expire_on_commit=False))
    monkeypatch.setattr(daemon, 'run_ticket', run_ticket)
    run = await db.get(Run, 'r')
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    first = (await wakes(db))[0]
    run.lifecycle = {**run.lifecycle, 'token_budget_remeasurements': [{'lane': 'optimization', 'status': 'running'}]}
    await db.commit()
    await daemon._process_wakeup(db, first)
    await db.refresh(first)
    await db.refresh(run)
    assert first.status == 'deferred' and first.heartbeat_run_id is None
    assert first.payload['deferred_reason'] == 'measurement_revision_pending'
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    assert len(await wakes(db)) == 1  # No queue churn while the gate remains closed.
    run.lifecycle = {**run.lifecycle, 'token_budget_remeasurements': []}
    await db.commit()
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    await wake_checkpoint_orchestrator(db, run, 'new', 'inference')
    assert [w.status for w in await wakes(db)] == ['deferred', 'queued']
    assert (await db.get(Ticket, 'orch')).repair_attempts == 0


@pytest.mark.asyncio
async def test_exact_activation_link_survives_a_later_request_queued_before_start(db):
    from zevo.engine.run.wakeup import bind_wakeup_heartbeat
    run, train, orch = await db.get(Run, 'r'), await db.get(Ticket, 'train'), await db.get(Ticket, 'orch')
    now = datetime.now(timezone.utc)
    payload = {'adaptive_checkpoint_request_id': 'new', 'adaptive_checkpoint_phase': 'inference', 'activation_link_recorded': True}
    first = AgentWakeupRequest(id='first', agent_id='orchestrator', ticket_id='orch', source='on_demand',
        status='running', created_at=now, payload=payload)
    later = AgentWakeupRequest(id='later', agent_id='orchestrator', ticket_id='orch', source='on_demand',
        status='queued', created_at=now + timedelta(seconds=1), payload=payload)
    hb = HeartbeatRun(id='exact-hb', ticket_id='orch', agent_id='orchestrator', driver='test', model='test',
        started_at=now + timedelta(seconds=2), resolved_config={'mid_training': {
            'request_id': 'new', 'train_ticket_id': 'train', 'step': 1468, 'phase': 'inference'}})
    db.add_all([first, later, hb])
    await db.flush()
    await bind_wakeup_heartbeat(db, first.id, orch, hb)
    await db.commit()
    history = await checkpoint_orchestration_history(db, run, train)
    assert [(r['wakeup_id'], r['heartbeat_id']) for r in history] == [('first', 'exact-hb'), ('later', '')]
    first.heartbeat_run_id = None
    first.payload = {k: v for k, v in payload.items() if k != 'activation_link_recorded'}
    await db.commit()
    history = await checkpoint_orchestration_history(db, run, train)
    assert history[0]['heartbeat_id'] == '' and history[0]['activation_link_known'] is False


@pytest.mark.asyncio
@pytest.mark.parametrize('agent,prefix', [('inference', 'mid-infer'), ('evaluation', 'mid-eval')])
async def test_restore_verified_child_is_idempotent(db, agent, prefix):
    from zevo.engine.run.adaptive_training import restore_checkpoint_link
    run = await db.get(Run, 'r')
    request = dict(run.lifecycle['adaptive_checkpoints']['new']['request'])
    child = Ticket(id=f'{prefix}-new', run_id='r', agent_id=agent, lane='optimization',
                   payload={'mid_training_checkpoint': request})
    db.add(child)
    await db.commit()
    await restore_checkpoint_link(db, run, 'new', agent)
    await db.commit()
    await restore_checkpoint_link(db, run, 'new', agent)
    assert run.lifecycle['adaptive_checkpoints']['new'][f'{agent}_ticket_id'] == child.id
    notices = list((await db.scalars(select(TicketNotice).where(
        TicketNotice.code == 'checkpoint.handoff_link_restored'))).all())
    assert len(notices) == 1


@pytest.mark.asyncio
async def test_restore_rejects_mismatched_checkpoint(db):
    from zevo.engine.run.adaptive_training import restore_checkpoint_link
    run = await db.get(Run, 'r')
    db.add(Ticket(id='mid-infer-new', run_id='r', agent_id='inference', lane='optimization',
                  payload={'mid_training_checkpoint': {'ticket_id': 'train', 'step': 1}}))
    await db.commit()
    with pytest.raises(ValueError, match='identity'):
        await restore_checkpoint_link(db, run, 'new', 'inference')
    assert not run.lifecycle['adaptive_checkpoints']['new'].get('inference_ticket_id')
