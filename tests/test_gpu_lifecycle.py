"""A failed child must not lose its GPU allocation or start a duplicate worker."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from zevo.db.models import Base, Run, Ticket, InfraInstance
from zevo.engine.run.gpu_controller import CONTROLLER_SOURCE, submit_workload
from zevo.engine.run.gpu_lifecycle import needs_stage_release


def wait_outcome(path: Path, process: subprocess.Popen):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if path.exists():
            return json.loads(path.read_text())
        assert process.poll() is None, "allocation controller exited unexpectedly"
        time.sleep(.05)
    raise AssertionError("workload outcome was not published")


def publish(root, name, script, *, digest=None):
    payload = dict(script=str(script), sha256=digest or hashlib.sha256(script.read_bytes()).hexdigest(),
                   ticket_id="train-1", run_id="run-1", cwd=str(root),
                   stdout=str(root / f"{name}.out"), stderr=str(root / f"{name}.err"))
    (root / 'requests' / f'{name}.json').write_text(json.dumps(payload))


def test_controller_survives_failure_then_runs_repaired_script(tmp_path):
    for name in ('requests', 'outcomes', 'cancel'):
        (tmp_path / name).mkdir()
    script = tmp_path / 'train.sh'
    script.write_text('echo traceback >&2\nexit 1\n')
    publish(tmp_path, '01', script)
    process = subprocess.Popen([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '20'])
    try:
        assert wait_outcome(tmp_path / 'outcomes/01.json', process)['exit_code'] == 1
        assert process.poll() is None
        script.write_text('echo checkpoint > checkpoint.txt\n')
        publish(tmp_path, '02', script)
        assert wait_outcome(tmp_path / 'outcomes/02.json', process)['exit_code'] == 0
        assert (tmp_path / 'checkpoint.txt').read_text().strip() == 'checkpoint'
        assert process.poll() is None
        (tmp_path / 'release').touch()
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


def test_controller_rejects_modified_script_and_has_idle_deadline(tmp_path):
    for name in ('requests', 'outcomes', 'cancel'):
        (tmp_path / name).mkdir()
    script = tmp_path / 'train.sh'
    script.write_text('touch should-not-exist\n')
    publish(tmp_path, '01', script, digest='wrong')
    process = subprocess.Popen([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '1'])
    try:
        result = wait_outcome(tmp_path / 'outcomes/01.json', process)
        assert result['exit_code'] != 0 and 'changed' in result['error']
        assert not (tmp_path / 'should-not-exist').exists()
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.mark.parametrize('mode,state,expected', [
    ('per_stage', 'repairing', False), ('per_run', 'repairing', False),
    ('per_stage', 'waiting_external', False), ('per_stage', 'succeeded', True),
    ('per_run', 'succeeded', False), ('per_stage', 'failed', True),
])
def test_release_boundary(mode, state, expected):
    assert needs_stage_release(SimpleNamespace(gpu_allocation_mode=mode),
                               SimpleNamespace(status=state, agent_id='train')) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,next_ticket,reuses,live', [
    ('per_stage', 'train-1', True, True), ('per_run', 'infer-1', True, True),
    ('per_stage', 'infer-1', False, True),
    ('per_run', 'infer-1', False, 'missing'),
    ('per_run', 'train-1', False, 'continuation'),
    ('per_run', 'infer-1', False, 'retiring'),
    ('per_run', 'infer-1', False, 'COMPLETING'),
    ('per_run', 'infer-1', False, 'UNKNOWN'),
    ('per_submission', 'train-1', False, False),
    ('per_submission', 'train-1', False, 'RUNNING'),
    ('per_submission', 'train-1', False, 'PENDING'),
    ('per_submission', 'train-1', False, 'CONFIGURING'),
    ('per_submission', 'train-1', False, 'SUSPENDED'),
    ('per_submission', 'train-1', False, 'UNKNOWN'),
    ('per_submission', 'train-1', False, 'COMPLETING'), ('per_run', 'infer-1', False, False),
])
@pytest.mark.parametrize("reservation", ["", "reserved"])
@pytest.mark.parametrize("retirement_failure", [False, True])
@pytest.mark.parametrize("nodes", [1, 2])
async def test_repair_and_cross_stage_allocation_reuse(tmp_path, monkeypatch, mode, next_ticket, reuses, live, retirement_failure, reservation, nodes):
    from zevo.engine.run import remote_jobs
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    commands = []
    async def ssh(info, command, **kwargs):
        commands.append(command)
        if 'squeue -h' in command or 'sbatch --parsable' in command:
            assert 'export SITE_SLURM=1' in command
        if "squeue -h" in command:
            if live == 'missing':
                return dict(ok=False, error='Login banner\nslurm_load_jobs error: Invalid job id specified\n')
            return dict(ok=True, stdout=(live if isinstance(live, str) and live != 'continuation' else 'RUNNING') + '\n' if live else '')
        if 'sbatch --parsable' in command and reservation:
            assert f'#SBATCH --reservation={reservation}' in script.with_name('allocation-controller.sbatch').read_text()
        if 'sacct -n -X' in command:
            return dict(ok=True, stdout='123|TIMEOUT\n')
        return dict(ok=True, stdout='456\n' if 'sbatch --parsable' in command else '123\n')
    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    script = tmp_path / 'train.sbatch'
    # A subsequent per-stage workload can request a smaller, single-node shape.
    next_gpus, next_nodes = (4, 1) if mode == 'per_stage' and next_ticket != 'train-1' else (8, nodes)
    script.write_text(f'#!/bin/bash\n#SBATCH --nodes={next_nodes}\n#SBATCH --gpus={next_gpus}\nexit 0\n')
    contract = SimpleNamespace(num_gpus=next_gpus, nodes=next_nodes, script_path=str(script),
        remote_script_path='/remote/train.sh', remote_work_dir='/remote',
        stdout_path='/remote/out', stderr_path='/remote/err')
    async with Session() as session:
        run = Run(id='run-1', metric='accuracy', gpu_allocation_mode=mode, iteration_budget=2)
        ticket = Ticket(id=next_ticket, run_id=run.id, agent_id='train')
        owner = InfraInstance(id='owner', run_id=run.id, ticket_id='train-1',
            instance_id='123', provider='cluster', gpu_count=8,
            meta=dict(controller_directory='/controller', scheduler_state='FAILED', nodes=nodes,
                controller_script_snapshot=f'#SBATCH --reservation={reservation}' if reservation else ''))
        session.add_all([run, ticket, owner])
        await session.commit()
        if live == 'retiring':
            from zevo.engine.run.resource_recovery import KEY
            run.lifecycle = {KEY: {'train-1': {'owner_id': owner.id, 'kind': 'continuation', 'phase': 'stopping'}}}
        kwargs = dict(run=run, ticket=ticket, contract=contract,
            info=SimpleNamespace(cluster=SimpleNamespace(workdir='/remote', env_setup='export SITE_SLURM=1', reservation=reservation), resource_plan=SimpleNamespace(min_ram_gb=64, min_cpus=8, time_limit_hours=4)),
            heartbeat_id='h2', sha256='digest')
        publication = {"attempted": False}
        kwargs["publication"] = publication
        if live == "continuation":
            kwargs["continuation"] = {"source_job_id": "123"}
        if retirement_failure and (live == 'missing' or not live):
            from sqlalchemy import event
            from sqlalchemy.exc import DBAPIError
            class Deadlock(Exception):
                sqlstate = '40P01'
            def fail_retirement(conn, cursor, statement, parameters, context, executemany):
                if statement.startswith('UPDATE infra_instances'):
                    raise DBAPIError(statement, parameters, Deadlock('retirement deadlock'))
            event.listen(engine.sync_engine, 'before_cursor_execute', fail_retirement)
            with pytest.raises(DBAPIError):
                async with session.begin_nested():
                    await submit_workload(session, **kwargs)
            assert not publication['attempted']
            assert not any('sbatch --parsable' in c for c in commands)
            event.remove(engine.sync_engine, 'before_cursor_execute', fail_retirement)
            await session.refresh(owner)
            assert owner.released_at is None
        if live == 'retiring':
            job, meta = await submit_workload(session, **kwargs)
            assert job == '' and meta['scheduler_state'] == 'WAITING_RESOURCES'
            assert not commands  # No reuse/publication while retirement owns it.
        elif mode == 'per_run' and live == 'COMPLETING':
            job, meta = await submit_workload(session, **kwargs)
            assert job == '' and meta['scheduler_state'] == 'WAITING_RESOURCES'
            assert owner.released_at is None
            assert not publication['attempted']
            assert not any('sbatch --parsable' in c for c in commands)
        elif mode == 'per_run' and live == 'UNKNOWN':
            with pytest.raises(ValueError, match='not reusable or terminal'):
                await submit_workload(session, **kwargs)
            assert owner.released_at is None
            assert not any('sbatch --parsable' in c for c in commands)
        elif mode == 'per_submission' and live:
            if live == 'UNKNOWN':
                with pytest.raises(ValueError, match='cannot verify the previous submission'):
                    await submit_workload(session, **kwargs)
            else:
                job, meta = await submit_workload(session, **kwargs)
                assert job == '' and meta['scheduler_state'] == 'WAITING_RESOURCES'
            assert owner.released_at is None
            assert not publication['attempted']
            assert not any('sbatch --parsable' in c for c in commands)
            if live != 'UNKNOWN':
                # A later scheduler check confirms termination, then publishes
                # exactly one new allocation instead of reusing the old JOBID.
                live = False
                await assert_submission(session, kwargs, False, commands, tmp_path, mode)
                assert owner.released_at is not None
                assert sum('sbatch --parsable' in c for c in commands) == 1
        else:
            if live == "continuation":
                job, meta = await submit_workload(session, **kwargs)
                assert any('/controller/release' in command for command in commands)
                assert job == '' and meta['scheduler_state'] == 'WAITING_RESOURCES'
                assert not any('sbatch --parsable' in c for c in commands)
                assert owner.released_at is None  # watcher owns terminal confirmation
                live = False
            await assert_submission(session, kwargs, reuses, commands, tmp_path, mode)
            if live == 'missing' or not live:
                assert owner.released_at is not None
                assert owner.status == 'released'
                assert sum('sbatch --parsable' in c for c in commands) == 1
    await engine.dispose()


async def assert_submission(session, kwargs, reuses, commands, tmp_path, mode):
    job, meta = await submit_workload(session, **kwargs)
    if mode != 'per_run':
        contract = kwargs['contract']
        assert meta['allocation_resources'] == dict(num_gpus=contract.num_gpus,
            nodes=contract.nodes, gpus_per_node=contract.num_gpus // contract.nodes)
    if mode == 'per_submission':
        assert meta['controller_directory'] == '/remote/.zevo-allocations/h2'
        assert (tmp_path / 'allocation-controller.sbatch').read_text().rstrip().endswith('1800 1')
    assert job == ('123' if reuses else '456')
    assert bool(meta['allocation_owner_row_id']) is reuses
    assert any('sbatch --parsable' in c for c in commands) is not reuses

@pytest.mark.parametrize("single_workload", [False, True])
def test_cancel_stops_child_but_retains_controller(tmp_path, single_workload):
    for name in ('requests', 'outcomes', 'cancel'):
        (tmp_path / name).mkdir()
    script = tmp_path / 'train.sh'
    script.write_text('echo $$ > child.pid\nexec sleep 60\n')
    publish(tmp_path, '01', script)
    process = subprocess.Popen([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '20', str(int(single_workload))])
    try:
        deadline = time.monotonic() + 5
        while not (tmp_path / 'child.pid').exists() and time.monotonic() < deadline:
            time.sleep(.05)
        child_pid = int((tmp_path / 'child.pid').read_text())
        (tmp_path / 'cancel/01').touch()
        assert wait_outcome(tmp_path / 'outcomes/01.json', process)['exit_code'] != 0
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
        if single_workload:
            assert process.wait(timeout=5) != 0
        else:
            assert process.poll() is None
            (tmp_path / "release").touch()
            assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.mark.parametrize('estimate,buffer,platform,user,minutes', [
    (8, None, 336, 0, 600), (8, 3, 10, 0, 600),
    (8, 3, 336, 9, 540), (8, 0, None, 0, 480),
    (8, 3, 336, 1.009, 60), (None, None, None, 0, 240),
])
def test_whole_run_walltime_caps(estimate, buffer, platform, user, minutes):
    from zevo.engine.run.gpu_controller import run_walltime_plan
    plan = SimpleNamespace(estimated_run_hours=estimate, runtime_buffer_hours=buffer,
                           platform_max_runtime_hours=platform, time_limit_hours=4)
    assert run_walltime_plan(plan, user)['requested_minutes'] == minutes


def test_run_controller_waits_for_next_stage_without_idle_expiry(tmp_path):
    for name in ('requests', 'outcomes', 'cancel'):
        (tmp_path / name).mkdir()
    process = subprocess.Popen([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '0'])
    try:
        time.sleep(1.2)
        assert process.poll() is None
        script = tmp_path / 'next.sh'
        script.write_text('echo next-stage\n')
        publish(tmp_path, 'next', script)
        assert wait_outcome(tmp_path / 'outcomes/next.json', process)['exit_code'] == 0
        (tmp_path / 'release').touch()
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize('state,released', [('COMPLETED', True), ('RUNNING', False), ('', False)])
async def test_owner_monitor_after_source_ticket_completed(monkeypatch, state, released):
    from zevo.engine.run.scheduler import reconciler
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    async def connection(*args):
        return dict(host='test', user='test')
    async def query(**kwargs):
        assert not kwargs.get('outcome_path')
        return state, '0:0', '', None
    monkeypatch.setattr(reconciler, '_slurm_connection', connection)
    monkeypatch.setattr(reconciler, '_query_slurm_job', query)
    async with Session() as session:
        run = Run(id='run', metric='accuracy', status='running')
        ticket = Ticket(id='data', run_id='run', agent_id='data', status='succeeded')
        owner = InfraInstance(id='owner', run_id='run', ticket_id='data',
            provider='cluster', instance_id='123', status='ready',
            meta=dict(controller_directory='/controller', scheduler_state='COMPLETED'))
        alias = InfraInstance(id='alias', run_id='run', ticket_id='data',
            provider='cluster', instance_id='123', status='ready',
            meta=dict(controller_directory='/controller', allocation_owner_row_id='owner'))
        session.add_all([run, ticket, owner, alias])
        await session.commit()
        assert await reconciler._reconcile_slurm_allocation_owners(session) == 1
        assert (owner.released_at is not None) is released
        assert (alias.released_at is not None) is released
        assert ticket.status == 'succeeded'
        assert owner.meta['scheduler_state'] == 'COMPLETED'
    await engine.dispose()


@pytest.mark.parametrize('provider,lane,state,expected', [
    # A successful optimization Inference on a direct host feeds the engine's
    # held-out chain on the same device: keep the rental.
    ('cloud', 'optimization', 'succeeded', False),
    ('cloud', 'optimization', 'degraded', False),
    ('instance', 'optimization', 'succeeded', False),
    # Held-out Evaluation now also consumes the instance: keep it until scoring.
    ('cloud', 'held_out_test', 'succeeded', False),
    # A failed Inference spawns nothing: release.
    ('cloud', 'optimization', 'failed', True),
    # Cluster allocations are controller-owned; the rule does not apply.
    ('cluster', 'optimization', 'succeeded', True),
])
def test_per_stage_release_waits_for_the_engine_held_out_chain(provider, lane, state, expected):
    run = SimpleNamespace(gpu_allocation_mode='per_stage', gpu_provider=provider)
    ticket = SimpleNamespace(status=state, agent_id='inference', lane=lane)
    assert needs_stage_release(run, ticket) is expected


def test_train_release_boundary_is_unchanged_on_cloud():
    run = SimpleNamespace(gpu_allocation_mode='per_stage', gpu_provider='cloud')
    assert needs_stage_release(run, SimpleNamespace(status='succeeded', agent_id='train', lane='optimization')) is True
    assert needs_stage_release(run, SimpleNamespace(status='repairing', agent_id='train', lane='optimization')) is False


@pytest.mark.parametrize("exit_code", [0, 7])
def test_single_submission_exits_and_preserves_artifacts(tmp_path, exit_code):
    for name in ("requests", "outcomes", "cancel"):
        (tmp_path / name).mkdir()
    script = tmp_path / "work.sh"
    script.write_text(f"echo checkpoint > checkpoint.txt\nexit {exit_code}\n")
    publish(tmp_path, "01", script)
    second = tmp_path / "second.sh"
    second.write_text("touch must-not-run\n")
    publish(tmp_path, "02", second)
    process = subprocess.Popen([sys.executable, "-c", CONTROLLER_SOURCE, str(tmp_path), "1800", "1"])
    try:
        assert process.wait(timeout=10) == exit_code
        assert json.loads((tmp_path / "outcomes/01.json").read_text())["exit_code"] == exit_code
        assert (tmp_path / "checkpoint.txt").read_text().strip() == "checkpoint"
        assert not (tmp_path / "must-not-run").exists()
        assert not (tmp_path / "outcomes/02.json").exists()
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize("state,released", [("COMPLETING", False), ("RUNNING", False), ("", False), ("FAILED", True), ("COMPLETED", True)])
async def test_outcome_does_not_release_allocation_before_slurm(monkeypatch, state, released):
    from unittest.mock import AsyncMock
    from zevo.engine.run.scheduler import reconciler
    output = f'QUEUE={state}\nWORKLOAD={{"exit_code": 0}}\n'.encode()
    process = SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(output, b"")))
    monkeypatch.setattr(reconciler.asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    result = await reconciler._query_slurm_job(connection={"host": "host", "user": "user", "key": "/test/key"}, job_id="123", outcome_path="/shared/outcome.json")
    assert result[0] == "COMPLETED"
    assert result[2].startswith("[workload-released]" if released else "[workload-retained]")


@pytest.mark.asyncio
@pytest.mark.parametrize("queue,accounting,expected", [
    ({"ok": True, "stdout": "RUNNING\n"}, None, "RUNNING"),
    ({"ok": True, "stdout": "COMPLETING\n"}, None, "COMPLETING"),
    ({"ok": True, "stdout": "TIMEOUT\n"}, None, "TIMEOUT"),
    ({"ok": True, "stdout": ""}, {"ok": True, "stdout": "123|TIMEOUT\n123.batch|COMPLETED\n"}, "TIMEOUT"),
    ({"ok": False, "error": "slurm_load_jobs error: Invalid job id specified"},
     {"ok": True, "stdout": "123|CANCELLED by 42\n"}, "CANCELLED"),
    ({"ok": False, "error": "Connection timed out"}, None, None),
    ({"ok": False, "error": "Permission denied (publickey)"}, None, None),
    ({"ok": True, "stdout": ""}, {"ok": False, "error": "accounting unavailable"}, None),
    ({"ok": True, "stdout": ""}, {"ok": True, "stdout": ""}, None),
    ({"ok": True, "stdout": ""}, {"ok": True, "stdout": "124|COMPLETED\n123.batch|COMPLETED\n"}, None),
    ({"ok": True, "stdout": ""}, {"ok": True, "stdout": "123|RUNNING\n123|TIMEOUT\n"}, None),
])
async def test_retained_allocation_accounting_fallback(monkeypatch, queue, accounting, expected):
    from zevo.engine.run import remote_jobs
    from zevo.engine.run.gpu_controller import _retained_allocation_state
    calls = []

    async def ssh(info, command, **kwargs):
        calls.append(command)
        assert 'export SITE_SLURM=1' in command
        if 'squeue -h' in command:
            return queue
        assert accounting is not None
        assert 'sacct -n -X -j 123 --format=JobIDRaw,State%40 -P' in command
        return accounting

    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    info = SimpleNamespace(cluster=SimpleNamespace(env_setup='export SITE_SLURM=1'))
    if expected is None:
        with pytest.raises(ValueError, match='cannot verify the retained allocation'):
            await _retained_allocation_state(info, '123')
    else:
        assert await _retained_allocation_state(info, '123') == expected
    assert len(calls) == (1 if accounting is None else 2)

@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['train', 'inference', 'data', 'evaluation'])
@pytest.mark.parametrize('status', ['running', 'repairing', 'waiting_external'])
@pytest.mark.parametrize('released', [True, False])
async def test_retained_allocation_keeps_stage_turn_through_repair(monkeypatch, stage, status, released):
    from datetime import datetime, timezone
    from zevo.engine.run import remote_jobs

    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    commands = []

    async def ssh(info, command, **kwargs):
        commands.append(command)
        return dict(ok=True, stdout='RUNNING\n' if 'squeue -h' in command else '123\n')

    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    try:
        async with Session() as session:
            run = Run(id='run', metric='accuracy', gpu_allocation_mode='per_run')
            previous = Ticket(id='previous', run_id=run.id, agent_id='train', status='succeeded')
            consumer = Ticket(id='consumer', run_id=run.id, agent_id=stage, status=status)
            ticket = Ticket(id='next', run_id=run.id, agent_id='inference')
            owner = InfraInstance(id='owner', run_id=run.id, ticket_id=previous.id,
                provider='cluster', instance_id='123', gpu_count=4,
                meta=dict(controller_directory='/controller', nodes=1))
            claim = InfraInstance(id='claim', run_id=run.id, ticket_id=consumer.id,
                provider='cluster', instance_id='123', gpu_count=4,
                released_at=datetime.now(timezone.utc) if released else None,
                meta=dict(controller_directory='/controller', allocation_owner_row_id=owner.id,
                          scheduler_state='FAILED' if released else 'RUNNING'))
            session.add_all([run, previous, consumer, ticket, owner, claim])
            await session.commit()
            kwargs = dict(run=run, ticket=ticket,
                contract=SimpleNamespace(num_gpus=4, nodes=1, remote_script_path='/infer.sh',
                    remote_work_dir='/remote', stdout_path='/out', stderr_path='/err'),
                info=SimpleNamespace(cluster=SimpleNamespace(env_setup='')),
                heartbeat_id='next-hb', sha256='digest')
            job, submitted = await submit_workload(session, **kwargs)
            assert job == ''
            assert submitted['scheduler_state'] == 'WAITING_RESOURCES'
            assert submitted['stage_queue']['blocked_by_ticket_id'] == consumer.id
            assert commands == []  # no remote work, even if the old allocation expired
            consumer.status = 'succeeded'
            await session.commit()
            job, submitted = await submit_workload(session, **kwargs)
            assert job == '123' and submitted['allocation_owner_row_id'] == owner.id
    finally:
        await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize('scenario', ['yielded', 'running', 'resumed', 'wrong_checkpoint', 'wrong_row', 'unverified', 'other_consumer', 'previous_segment', 'released_checkpoint', 'foreign_allocation', 'newer_train'])
@pytest.mark.parametrize('agent', ['inference', 'evaluation'])
async def test_checkpoint_inference_borrows_only_verified_idle_train_allocation(monkeypatch, scenario, agent):
    from zevo.engine.run import remote_jobs
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    commands = []
    async def ssh(info, command, **kwargs):
        commands.append(command)
        return dict(ok=True, stdout='RUNNING\n' if 'squeue -h' in command else '123\n')
    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    request = dict(request_id='checkpoint-111', ticket_id='train-1', step=111)
    stage = dict(request=request, job_row_id='owner', inference_ticket_id='infer-1', evaluation_ticket_id='infer-1', resume_queued=False)
    meta = dict(controller_directory='/controller', scheduler_state='COMPLETED', nodes=1,
                checkpoint_yield='checkpoint-111',
                controller_outcome_path='/controller/outcomes/train.json',
                scheduler_reason='[workload-retained] workload exited')
    if scenario == 'running':
        meta['scheduler_state'] = 'RUNNING'
    if scenario == 'resumed':
        stage['resume_queued'] = True
    if scenario == 'wrong_row':
        stage['job_row_id'] = 'old-row'
    async with Session() as session:
        run = Run(id='run-1', metric='accuracy', gpu_allocation_mode='per_run',
                  lifecycle={'adaptive_checkpoints': {} if scenario == 'unverified' else {'checkpoint-111': stage}})
        train = Ticket(id='train-1', run_id=run.id, agent_id='train', status='waiting_external')
        ticket = Ticket(id='infer-1', run_id=run.id, agent_id=agent,
                        payload={'mid_training_checkpoint': {**request, 'step': 222} if scenario == 'wrong_checkpoint' else request})
        owner = InfraInstance(id='owner', run_id=run.id, ticket_id=train.id, instance_id='123',
                              provider='cluster', gpu_count=4, meta=meta)
        session.add_all([run, train, ticket, owner])
        if scenario in {'released_checkpoint', 'foreign_allocation', 'newer_train'}:
            from datetime import datetime, timezone, timedelta
            now = datetime.now(timezone.utc)
            owner.created_at = now - timedelta(hours=1)
            owner.meta = {**meta, 'checkpoint_yield': 'previous-checkpoint', 'checkpoint_resume': 'previous-checkpoint'}
            stage['job_row_id'] = 'latest-checkpoint'
            run.lifecycle = {'adaptive_checkpoints': {'checkpoint-111': dict(stage)}}
            session.add(InfraInstance(id='latest-checkpoint', run_id=run.id, ticket_id=train.id,
                instance_id='456' if scenario == 'foreign_allocation' else '123', provider='cluster',
                released_at=now, created_at=now, status='released',
                meta={**meta, 'allocation_owner_row_id': 'another-owner' if scenario == 'foreign_allocation' else owner.id}))
            if scenario == 'newer_train':
                session.add(InfraInstance(id='newer', run_id=run.id, ticket_id=train.id,
                    instance_id='123', provider='cluster', created_at=now + timedelta(seconds=1),
                    meta={'controller_directory': '/controller', 'scheduler_state': 'RUNNING', 'allocation_owner_row_id': owner.id}))
        if scenario == 'previous_segment':
            from datetime import datetime, timezone, timedelta
            session.add(InfraInstance(id='previous-train-row', run_id=run.id, ticket_id=train.id,
                instance_id='123', provider='cluster', gpu_count=4,
                created_at=datetime.now(timezone.utc) - timedelta(hours=1),
                meta={**meta, 'allocation_owner_row_id': 'owner', 'checkpoint_yield': 'previous-checkpoint',
                      'checkpoint_resume': 'previous-checkpoint'}))
        if scenario == 'other_consumer':
            session.add_all([
                Ticket(id='other', run_id=run.id, agent_id='inference', status='running'),
                InfraInstance(id='other-row', run_id=run.id, ticket_id='other', provider='cluster',
                              instance_id='123', meta={'controller_directory': '/controller', 'allocation_owner_row_id': 'owner'}),
            ])
        await session.commit()
        kwargs = dict(run=run, ticket=ticket,
                      contract=SimpleNamespace(num_gpus=4, nodes=1, remote_script_path='/infer.sh',
                          remote_work_dir='/remote', stdout_path='/out', stderr_path='/err'),
                      info=SimpleNamespace(cluster=SimpleNamespace(env_setup='')),
                      heartbeat_id='infer-hb', sha256='digest')
        if scenario in {'yielded', 'previous_segment', 'released_checkpoint'}:
            job, submitted = await submit_workload(session, **kwargs)
            assert job == '123' and submitted['allocation_owner_row_id'] == 'owner'
            assert any('infer-hb' in command for command in commands)
        else:
            job, submitted = await submit_workload(session, **kwargs)
            assert job == '' and submitted['scheduler_state'] == 'WAITING_RESOURCES'
            assert not any('infer-hb' in command for command in commands)
    await engine.dispose()


@pytest.mark.parametrize('mode,iterations,continuous', [
    ('full_pipeline', 0, True), ('customized_pipeline', 0, True), ('auto', 0, True),
    ('single_stage', 0, False), ('full_pipeline', 2, False), ('auto', 1, False),
])
def test_walltime_policy_uses_real_run_horizon(mode, iterations, continuous):
    from zevo.engine.run.gpu_controller import is_continuous_optimization
    assert is_continuous_optimization(SimpleNamespace(mode=mode, iteration_budget=iterations)) is continuous


@pytest.mark.parametrize('continuous,cap,user,remaining,minutes', [
    (True, 24, 0, None, 1440),  # The 88755587 regression: 13.7 + 3.4 must not cap an unlimited run.
    (True, 168, 0, None, 10080),
    (False, 168, 0, None, 300),  # A four-hour task does not request seven days.
    (True, 24, 10, 3, 180),
    (False, 24, 10, 3, 180),
    (True, 24, 10, 0.025, 1),  # Never round beyond the remaining cap.
])
def test_continuous_and_finite_walltime(continuous, cap, user, remaining, minutes):
    from zevo.engine.run.gpu_controller import run_walltime_plan
    plan = SimpleNamespace(estimated_run_hours=13.7 if continuous else 4,
                           runtime_buffer_hours=3.4 if continuous else None,
                           time_limit_hours=18, platform_max_runtime_hours=cap,
                           platform_runtime_limit_evidence='verified selected QoS MaxWall')
    result = run_walltime_plan(plan, user, continuous=continuous, remaining_runtime_hours=remaining)
    assert result['requested_minutes'] == minutes
    assert result['policy'] == ('continuous_platform_limit' if continuous else 'finite_estimate_with_buffer')
    assert result['remaining_runtime_hours'] == remaining


@pytest.mark.parametrize('remaining', [0, -1, 0.001])
def test_exhausted_runtime_cannot_be_reinterpreted_as_unlimited(remaining):
    from zevo.engine.run.gpu_controller import run_walltime_plan
    plan = SimpleNamespace(time_limit_hours=4, platform_max_runtime_hours=24,
                           platform_runtime_limit_evidence='verified')
    with pytest.raises(ValueError, match='exhausted|one-minute'):
        run_walltime_plan(plan, 10, continuous=True, remaining_runtime_hours=remaining)


@pytest.mark.parametrize('cap,evidence', [(None, ''), (24, '')])
def test_unknown_continuous_cap_requires_discovery(cap, evidence):
    from zevo.engine.run.gpu_controller import run_walltime_plan
    plan = SimpleNamespace(time_limit_hours=18, platform_max_runtime_hours=cap,
                           platform_runtime_limit_evidence=evidence)
    with pytest.raises(ValueError, match='refresh Infrastructure discovery'):
        run_walltime_plan(plan, continuous=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('mode,iterations,user,remaining,minutes', [
    ('full_pipeline', 0, 0, None, 1440),
    ('full_pipeline', 2, 0, None, 300),
    ('single_stage', 0, 0, None, 300),
    ('full_pipeline', 0, 10, 3, 180),
    ('full_pipeline', 2, 10, 0, None),
])
async def test_new_allocation_applies_policy_and_current_remaining_budget(
        tmp_path, monkeypatch, mode, iterations, user, remaining, minutes):
    from zevo.engine.run import remote_jobs
    from zevo.engine.cost import budget
    engine = create_async_engine('sqlite+aiosqlite:///:memory:')
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    commands, budget_reads = [], []
    async def ssh(info, command, **kwargs):
        commands.append(command)
        return {'ok': True, 'stdout': '123\n'}
    async def snapshot(session, run_id):
        budget_reads.append(run_id)
        return SimpleNamespace(remaining_runtime_hours=remaining)
    monkeypatch.setattr(remote_jobs, '_ssh', ssh)
    monkeypatch.setattr(budget, 'snapshot_for_run', snapshot)
    script = tmp_path / 'data.sbatch'
    script.write_text('#!/bin/bash\n#SBATCH --qos=priority\n#SBATCH --time=18:00:00\nexit 0\n')
    contract = SimpleNamespace(num_gpus=4, nodes=1, script_path=str(script),
        remote_script_path='/remote/data.sh', remote_work_dir='/remote',
        stdout_path='/remote/out', stderr_path='/remote/err')
    info = SimpleNamespace(cluster=SimpleNamespace(workdir='/remote', env_setup=''),
        resource_plan=SimpleNamespace(min_ram_gb=64, min_cpus=8, time_limit_hours=18,
            estimated_run_hours=4, runtime_buffer_hours=1, platform_max_runtime_hours=24,
            platform_runtime_limit_evidence='sacctmgr: selected priority MaxWall=24h'))
    try:
        async with Session() as session:
            run = Run(id='run-1', metric='accuracy', gpu_allocation_mode='per_run',
                      mode=mode, iteration_budget=iterations, max_runtime_hours=user)
            ticket = Ticket(id='data-1', run_id=run.id, agent_id='data')
            session.add_all([run, ticket])
            await session.commit()
            args = dict(run=run, ticket=ticket, contract=contract, info=info,
                        heartbeat_id='hb-1', sha256='digest')
            if minutes is None:
                with pytest.raises(ValueError, match='budget is exhausted'):
                    await submit_workload(session, **args)
                assert not commands
            else:
                _, meta = await submit_workload(session, **args)
                assert meta['allocation_walltime']['requested_minutes'] == minutes
                wrapper = script.with_name('allocation-controller.sbatch').read_text()
                assert f'#SBATCH --time={minutes}\n' in wrapper
                assert '#SBATCH --qos=priority' in wrapper
                assert len(commands) == 1
            assert budget_reads == (['run-1'] if user else [])
    finally:
        await engine.dispose()


def test_queued_evaluation_cancel_does_not_start_the_workload(tmp_path):
    for name in ('requests', 'outcomes', 'cancel'):
        (tmp_path / name).mkdir()
    script = tmp_path / 'evaluate.sh'
    script.write_text('touch scoring-started\n')
    publish(tmp_path, '01', script)
    (tmp_path / 'cancel/01').touch()
    process = subprocess.Popen([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '1'])
    try:
        result = wait_outcome(tmp_path / 'outcomes/01.json', process)
        assert result['exit_code'] == 130
        assert not (tmp_path / 'scoring-started').exists()
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
