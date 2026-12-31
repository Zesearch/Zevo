"""Checkpoint handoff advances only after each independently completed stage."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from zevo.db import Agent, Base, Run, Ticket, HeartbeatRun, ExecutionEvent, WorkProduct, AgentWakeupRequest, InfraInstance
from zevo.engine.run.adaptive_training import (
    reconcile_adaptive_training, validate_checkpoint_request, build_checkpoint_evaluation_input,
    handle_checkpoint_yield,
)


def bundle(root):
    root.mkdir()
    files = {}
    for role, content in {'questions': 'id,question\n1,Q\n', 'labels': 'id,answer\n1,A\n',
                          'sample_submission': 'id,prediction\n1,A\n',
                          'inference_config': 'frozen', 'predict_script': 'frozen'}.items():
        path = root / f'{role}.csv'
        path.write_text(content)
        files[role] = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    contract = {'split': 'validation', 'direction': 'max', 'members': [{'name': 'A', 'files': files,
        'metric': 'accuracy', 'answer_fields': ['answer'], 'evaluation_config': {}}]}
    path = root / 'contract.json'
    path.write_text(json.dumps(contract))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.asyncio
@pytest.mark.parametrize('handoff_error', [False, True])
@pytest.mark.parametrize('final', [False, True])
@pytest.mark.parametrize('streamed', [False, True])
@pytest.mark.parametrize('recover', [False, True])
async def test_checkpoint_pipeline_serial_and_retryable(tmp_path, monkeypatch, final, streamed, recover, handoff_error):
    from datetime import datetime, timezone
    from zevo.engine.run import remote_jobs
    from zevo.engine.agent.drivers.evaluation_runner import EvaluationRunnerDriver
    from zevo.engine.run.runner import _advance_measurements, _maybe_wake_supervisor, _apply_run_score_monitor
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    path, digest = bundle(tmp_path / 'bundle')
    key = 'a'*32
    request = {'request_id': key, 'ticket_id': 'train-1', 'step': 20, 'planned_steps': 20 if final else 100,
        'contract_sha256': digest, 'metrics_path': '/remote/train-1/adaptive/validation-20.json',
        'decision_path': f'/remote/train-1/adaptive/decision-{key}.json',
        'checkpoint': '/remote/train-1/adaptive/checkpoint-20', 'world_size': 1,
        'measurements': [], 'decisions': [], 'direction': 'max'}
    deliveries = []
    async def route(*args): return SimpleNamespace(ssh=None)
    async def ssh(info, command, **kwargs):
        if command.startswith('tail '):
            return {'ok': True, 'stdout': '__PROGRESS__:train-1:' + json.dumps({
                'phase': 'adaptive_checkpoint', 'adaptive_checkpoint_request': request})}
        if 'base64' in command:
            if handoff_error:
                return {'ok': False, 'error': 'NameError: __file__ is not defined'}
            return {'ok': True, 'stdout': 'checkpoint-verified'}
        deliveries.append(command)
        return {'ok': len(deliveries) > 1}
    monkeypatch.setattr(remote_jobs, '_device_info_for_ticket', route)
    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    async with Session() as db:
        run = Run(id='r', task_name='t', metric='accuracy', status='running', supervisor_ticket_id='orch',
            lifecycle={'adaptive_mid_training_evaluation': True, 'adaptive_validation_contracts': {'train-1': digest},
                       'adaptive_validation_contract_paths': {'train-1': str(path)}})
        train = Ticket(id='train-1', run_id='r', agent_id='train', status='waiting_external', iteration=1,
                       payload={'base_model': 'model'}, inputs={'device_info': {'artifact_role': 'device_info', 'path': '/device.json'}})
        job = InfraInstance(id='job', provider='cluster', instance_id='123', run_id='r', ticket_id=train.id,
                            meta={'scheduler_state': 'COMPLETED', 'submission_committed': True,
                                  'remote_workdir': '/remote/train-1', 'log_path': '/remote/train-1/slurm-123.out'})
        db.add_all([Agent(id=a, name=a, title=a, identity_path='') for a in ('inference', 'evaluation')])
        db.add_all([run, train, job, Ticket(id='orch', run_id='r', agent_id='orchestrator', status='succeeded'),
                    # Submission has handed ownership to the external workload.
                    HeartbeatRun(id='hb', ticket_id=train.id, agent_id='train', driver='stub', model='stub',
                                 finished_at=datetime.now(timezone.utc), exit_code=0)])
        await db.commit()
        if streamed:
            db.add(ExecutionEvent(ticket_id=train.id, heartbeat_id='hb', attempt_id='attempt', event_type='progress',
            phase='adaptive_checkpoint', current_step=20, extras={'execution_purpose': 'workload',
                'execution_id': job.id, 'adaptive_checkpoint_request': request}))
        await db.commit()
        from zevo.engine.run.scheduler.reconciler import _reconcile_slurm_stage_jobs
        assert await _reconcile_slurm_stage_jobs(db) == (0, 0)  # No final-model collect wake.
        if handoff_error:
            from zevo.engine.run.adaptive_training import checkpoint_orchestration_context, activation_validation_context
            assert 'NameError' in train.error_message
            assert train.status == 'waiting_external'
            assert not run.lifecycle.get('adaptive_checkpoints')
            blocked = checkpoint_orchestration_context(run)[0]
            assert blocked['phase'] == 'handoff_failed' and 'create_request' not in blocked
            wakes = (await db.scalars(select(AgentWakeupRequest))).all()
            assert len(wakes) == 1
            assert activation_validation_context(run.lifecycle, '', wakes[0].payload)['phase'] == 'handoff_failed'
            # Completing the first notification must not turn polling into an activation loop.
            wakes[0].status = 'completed'
            await db.commit()
            await _reconcile_slurm_stage_jobs(db)
            assert len((await db.scalars(select(AgentWakeupRequest))).all()) == 1
            from fastapi import HTTPException
            from zevo.engine.run.adaptive_training import create_checkpoint_stage
            from zevo.contracts.tickets import CreateTicketBody
            with pytest.raises(HTTPException, match='missing'):
                await create_checkpoint_stage(db, run, CreateTicketBody(run_id='r', agent_id='inference', checkpoint_request_id=key, payload={}, inputs={}))
            handoff_error = False
            # Discard only this test's notification to retain the exact pipeline assertions below.
            await db.delete(wakes[0])
            await db.commit()
        assert await handle_checkpoint_yield(db, run, train, job, dict(job.meta))
        assert not train.error_message
        assert not [f for f in run.lifecycle.get('adaptive_checkpoint_failures', {}).values() if not f['resolved']]
        from datetime import datetime, timezone
        from fastapi import HTTPException
        from zevo.api.routers.shared.tickets import create_ticket
        from zevo.contracts.tickets import CreateTicketBody
        from zevo.contracts.orchestrator import SupervisorAction
        from zevo.engine.run.runner import _release_emitted_child
        from zevo.engine.run.scheduler.bindings import resolve_input_bindings
        assert await db.get(Ticket, f'mid-infer-{key}') is None
        async def emit(agent):
            # A real Orchestrator activation creates the child via the ordinary API.
            for wake in (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.agent_id == 'orchestrator'))).scalars():
                wake.status = 'completed'
            active = HeartbeatRun(ticket_id='orch', agent_id='orchestrator', driver='stub', model='stub')
            db.add(active)
            await db.commit()
            body = CreateTicketBody(run_id='r', agent_id=agent, checkpoint_request_id=key, payload={}, inputs={})
            if agent == 'inference':
                premature = CreateTicketBody(run_id='r', agent_id='evaluation', checkpoint_request_id=key, payload={}, inputs={})
                with pytest.raises(HTTPException, match='has not succeeded'):
                    await create_ticket(premature, db)
            response = await create_ticket(body, db)
            child = await db.get(Ticket, response.id)
            assert (await create_ticket(body, db)).id == child.id
            # No child wake is released before the supervisor completes.
            assert not (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.ticket_id == child.id))).first()
            await resolve_input_bindings(db, run_id='r', inputs=child.inputs)
            active.finished_at = datetime.now(timezone.utc)
            await db.commit()
            await _release_emitted_child(db, supervisor=await db.get(Ticket, 'orch'),
                output=SupervisorAction(ticket_id='orch', action='emit_ticket', child_ticket_id=child.id), heartbeat_id=active.id)
            return child
        body = CreateTicketBody(run_id='r', agent_id='inference', checkpoint_request_id=key, payload={}, inputs={})
        with pytest.raises(HTTPException, match='active Orchestrator'):
            await create_ticket(body, db)
        if recover:
            # Reproduce the production startup failure: no heartbeat, invalid old binding.
            failed = Ticket(id=f'mid-infer-{key}', run_id='r', agent_id='inference', status='failed',
                            inputs={'checkpoint': {'path': request['checkpoint']}})
            db.add(failed)
            stages = dict(run.lifecycle['adaptive_checkpoints'])
            stages[key] = {**stages[key], 'inference_ticket_id': failed.id}
            run.lifecycle = {**run.lifecycle, 'adaptive_checkpoints': stages}
            await db.commit()
            await reconcile_adaptive_training(db)
            await reconcile_adaptive_training(db)
            assert run.lifecycle['adaptive_checkpoints'][key]['orchestrator_wake']['phase'] == 'repair_inference'
        infer = await emit('inference')
        assert infer.inputs['checkpoint']['artifact_role'] == 'checkpoint'
        assert train.status == 'waiting_external'
        assert (await db.execute(select(Ticket).where(Ticket.agent_id == 'evaluation'))).scalars().all() == []
        assert [w.agent_id for w in (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.status != 'coalesced'))).scalars()] == ['orchestrator', 'inference']
        infer.status = 'repairing'
        await db.commit()
        await reconcile_adaptive_training(db)
        assert not (await db.execute(select(Ticket).where(Ticket.agent_id == 'evaluation'))).scalars().all()
        artifact = tmp_path / 'predictions.csv'
        artifact.write_text('id,prediction\n1,A\n')
        infer.status = 'succeeded'
        db.add(WorkProduct(ticket_id=infer.id, role='predictions', path=str(artifact)))
        await db.commit()
        await reconcile_adaptive_training(db)
        await reconcile_adaptive_training(db)
        assert not (await db.execute(select(Ticket).where(Ticket.agent_id == 'evaluation'))).first()
        evaluation = await emit('evaluation')
        evaluations = (await db.execute(select(Ticket).where(Ticket.agent_id == 'evaluation'))).scalars().all()
        assert len(evaluations) == 1
        evaluation = evaluations[0]
        wakes = (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.status != 'coalesced'))).scalars().all()
        assert [w.agent_id for w in wakes] == ['orchestrator', 'inference', 'orchestrator', 'evaluation']
        work = tmp_path / 'evaluation'
        work.mkdir()
        inp = await build_checkpoint_evaluation_input(db, run, evaluation, str(work))
        result = await EvaluationRunnerDriver().run_agent(blueprint=None, input_payload=inp, workspace_dir=str(work))
        assert result.output.status == 'succeeded'
        for internal in (infer, evaluation):
            _apply_run_score_monitor(run, internal, result.output, {'score': 1})
            await _advance_measurements(db, internal, 1, result.output)
            await _maybe_wake_supervisor(db, internal)
        assert run.best_validation_score is None and not run.history
        evaluation.status = 'succeeded'
        db.add(WorkProduct(ticket_id=evaluation.id, role='metrics', path=result.output.metrics_path))
        await db.commit()
        await reconcile_adaptive_training(db)  # Failed remote delivery does not advance.
        assert not run.lifecycle['adaptive_checkpoints'][key]['metrics_delivered']
        await reconcile_adaptive_training(db)
        assert run.lifecycle['adaptive_checkpoints'][key]['metrics_delivered']
        await reconcile_adaptive_training(db)
        assert len(deliveries) == 2
        wakes = (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.status != 'coalesced'))).scalars().all()
        if final:
            assert [w.agent_id for w in wakes] == ['orchestrator', 'inference', 'orchestrator', 'evaluation', 'train']
        else:
            assert [w.agent_id for w in wakes] == ['orchestrator', 'inference', 'orchestrator', 'evaluation', 'orchestrator']
            assert train.status == 'waiting_external'
            decisions = dict(run.lifecycle['adaptive_training_requests'])
            decisions[key] = {**decisions[key], 'status': 'decided', 'decision': {'action': 'continue'}}
            run.lifecycle = {**run.lifecycle, 'adaptive_training_requests': decisions}
            active = HeartbeatRun(id='decision', ticket_id='orch', agent_id='orchestrator', driver='stub', model='stub')
            db.add(active)
            await db.commit()
            await reconcile_adaptive_training(db)
            assert train.status == 'waiting_external'  # Decision activation must finish first.
            from datetime import datetime, timezone
            active.finished_at = datetime.now(timezone.utc)
            await db.commit()
            await reconcile_adaptive_training(db)
        assert train.status == 'queued'
        assert job.meta['checkpoint_resume'] == key
        assert run.lifecycle['adaptive_checkpoints'][key]['resume_queued']
        await reconcile_adaptive_training(db)
        wakes = (await db.execute(select(AgentWakeupRequest).where(AgentWakeupRequest.agent_id == 'train'))).scalars().all()
        assert len(wakes) == 1 and wakes[0].payload['adaptive_resume_request_id'] == key
        with pytest.raises(ValueError, match='path'):
            validate_checkpoint_request({**request, 'metrics_path': '/other/validation-20.json'}, train, digest)
    await engine.dispose()


@pytest.mark.asyncio
async def test_checkpoint_inference_reuses_all_frozen_benchmarks(tmp_path, monkeypatch):
    from zevo.engine.run import runner
    from zevo.engine.run.adaptive_training import build_checkpoint_inference_input
    from zevo.contracts.infrastructure import SlurmStageJobContract
    path, _ = bundle(tmp_path / 'bundle')
    contract = json.loads(path.read_text())
    contract['members'] += [{**contract['members'][0], 'name': name} for name in ['B', 'C']]
    path.write_text(json.dumps(contract))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    train = Ticket(id='train-1', run_id='r', agent_id='train', lane='optimization')
    run = Run(id='r', gpu_provider='cluster', lifecycle={
        'adaptive_validation_contracts': {train.id: digest},
        'adaptive_validation_contract_paths': {train.id: str(path)}})
    request = {'ticket_id': train.id, 'request_id': 'a'*32, 'contract_sha256': digest,
        'step': 20, 'planned_steps': 100, 'world_size': 1, 'measurements': [], 'decisions': [],
        'checkpoint': '/remote/train-1/checkpoint-20', 'metrics_path': '/remote/train-1/validation-20.json',
        'decision_path': '/remote/train-1/decision-' + 'a'*32 + '.json'}
    files = contract['members'][0]['files']
    ticket = Ticket(id='mid-infer-a', run_id='r', agent_id='inference', lane='optimization', iteration=1,
        payload={'mid_training_checkpoint': request, 'model_source': 'checkpoint', 'base_model': 'model',
                 'scoring_set': str(path.parent / files['questions']['path']),
                 'sample_submission': str(path.parent / files['sample_submission']['path'])},
        inputs={'device_info': {'path': '/device.json'}, 'checkpoint': {'path': request['checkpoint']},
                'inference_config': {'path': str(path.parent / files['inference_config']['path'])}})
    class Session:
        async def get(self, model, key): return train
    async def slurm(**kwargs): return SlurmStageJobContract()
    async def forbidden(**kwargs): raise AssertionError('must not rebuild frozen suite from live Run config')
    monkeypatch.setattr(runner, '_slurm_stage_job_contract', slurm)
    monkeypatch.setattr(runner, '_build_validation_suite_members', forbidden)
    inp = await build_checkpoint_inference_input(Session(), run, ticket, str(tmp_path), 'vllm', {})
    assert [member.name for member in inp.suite_members] == ['B', 'C']
    assert all(member.configuration_mode == 'reuse' and member.predictions_validation_command for member in inp.suite_members)
    assert inp.reusable_predict_script_path == str(path.parent / files['predict_script']['path'])
    assert inp.checkpoint_path == request['checkpoint']
    assert inp.configuration_mode == 'reuse'
    assert 'labels' not in inp.model_dump_json()


@pytest.mark.asyncio
async def test_checkpoint_wakeup_preserves_identity_when_normal_wake_is_already_queued():
    from zevo.engine.run.wakeup import queue_wakeup
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async with Session() as db:
        db.add_all([Run(id='r', task_name='t', metric='accuracy'),
                    Ticket(id='orch', run_id='r', agent_id='orchestrator')])
        await db.commit()
        first = await queue_wakeup(db, agent_id='orchestrator', ticket_id='orch', source='cron')
        wake = await queue_wakeup(db, agent_id='orchestrator', ticket_id='orch', source='on_demand',
                                  payload={'adaptive_training_request_id': 'checkpoint'})
        assert wake.id == first.id and wake.payload['adaptive_training_request_id'] == 'checkpoint'
    await engine.dispose()


def test_checkpoint_activation_identity_keeps_dispatch_and_decision_separate():
    from zevo.engine.run.adaptive_training import activation_validation_context
    request = {'ticket_id': 'train', 'step': 100, 'status': 'pending'}
    lifecycle = {'adaptive_checkpoints': {'a': {'request': request}}, 'adaptive_training_requests': {'a': request}}
    dispatch = activation_validation_context(lifecycle, '', {'adaptive_checkpoint_request_id': 'a', 'adaptive_checkpoint_phase': 'inference'})
    assert dispatch == {'request_id': 'a', 'train_ticket_id': 'train', 'step': 100, 'phase': 'inference'}
    decision = activation_validation_context(lifecycle, '', {'adaptive_training_request_id': 'a'}, dispatch)
    assert 'phase' not in decision
    assert activation_validation_context(lifecycle, '', {}) is None


@pytest.mark.parametrize("fault", [None, "optimizer", "ledger", "step"])
def test_checkpoint_verifier_executes_without_file_or_runtime(tmp_path, fault):
    import subprocess
    import sys
    from zevo.engine.run.adaptive_training import checkpoint_verification_program
    checkpoint = tmp_path / "checkpoint-20"
    checkpoint.mkdir()
    (checkpoint / "trainer_state.json").write_text(json.dumps({"global_step": 20, "max_steps": 100}))
    for name in ["optimizer.pt", "scheduler.pt", "rng_state.pth", "model.safetensors"]:
        (checkpoint / name).write_bytes(b"inventory")
    request = {"checkpoint": str(checkpoint), "step": 20, "planned_steps": 100, "world_size": 1}
    (tmp_path / "adaptive-training.json").write_text(json.dumps({"pending_checkpoint": request}))
    if fault == "optimizer":
        (checkpoint / "optimizer.pt").unlink()
    elif fault == "ledger":
        (tmp_path / "adaptive-training.json").write_text('{}')
    elif fault == "step":
        (checkpoint / "trainer_state.json").write_text('{"global_step": 19, "max_steps": 100}')
    result = subprocess.run([sys.executable, "-I", "-c", checkpoint_verification_program(request)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert (result.returncode == 0) == (fault is None), result.stderr
    assert ("checkpoint-verified" in result.stdout) == (fault is None)
    assert "__file__" not in result.stderr
