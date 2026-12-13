"""Exercise the remote controller without requiring a live GPU allocation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest

from zevo.engine.run.gpu_controller import CONTROLLER_SOURCE, controller_script


def executable(path, body):
    path.write_text(body)
    path.chmod(0o755)


def request(root, name, body):
    script = root / (name + '.sbatch')
    script.write_text(body)
    (root / 'requests' / (name + '.json')).write_text(json.dumps({
        'script': str(script), 'sha256': hashlib.sha256(script.read_bytes()).hexdigest(),
        'ticket_id': name, 'run_id': 'run', 'cwd': str(root),
        'stdout': str(root / (name + '.out')), 'stderr': str(root / (name + '.err')),
    }))


def setup(tmp_path):
    for name in ['requests', 'outcomes', 'cancel', 'bin', 'proc']:
        (tmp_path / name).mkdir()
    (tmp_path / 'bin/bash').symlink_to('/bin/bash')
    return dict(os.environ, PATH=str(tmp_path / 'bin'), SLURM_JOB_ID='123')


@pytest.mark.parametrize('cpu_directive', ['--cpus-per-task=32', '--cpus-per-task 32', '-c 32', '-c32'])
def test_container_workload_then_native_reuses_host_controller(tmp_path, cpu_directive):
    env = setup(tmp_path)
    env.update(SLURM_CPUS_PER_TASK='41', SLURM_TRES_PER_TASK='cpu=32,gres/gpu=4',
               SLURM_MEM_PER_NODE='240000', SLURM_MEM_PER_CPU='6000',
               SLURM_NTASKS_PER_NODE='8', SLURM_GPU_BIND='map_gpu:0,1')
    executable(tmp_path / 'bin/squeue', '#!/bin/bash\nexit 0\n')
    executable(tmp_path / 'bin/scancel', '#!/bin/bash\nexit 0\n')
    executable(tmp_path / 'bin/srun', f'''#!{sys.executable}
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
assert os.environ['SLURM_CPUS_PER_TASK'] == '32'
assert os.environ['SLURM_TRES_PER_TASK'] == 'cpu=32'
assert not any(k in os.environ for k in ['SLURM_MEM_PER_NODE', 'SLURM_MEM_PER_CPU',
                                       'SLURM_NTASKS_PER_NODE', 'SLURM_GPU_BIND'])
pathlib.Path({str(tmp_path / 'srun-args.json')!r}).write_text(json.dumps(args))
pos = args.index('bash')
sys.exit(subprocess.call(args[pos:], env=dict(os.environ, INSIDE_CONTAINER='yes', CUDA_VISIBLE_DEVICES='2,3', SLURM_NTASKS='1', SLURM_CPUS_PER_TASK='41', SLURM_TRES_PER_TASK='cpu=32')))
''')
    request(tmp_path, '01-container', '''#!/bin/bash
#SBATCH --nodes=1
#SBATCH CPU_DIRECTIVE
#SBATCH --ntasks=4
#SBATCH --gpus-per-task=1
#SBATCH --mem=64G
#SBATCH --container-image=/images/test.sqsh
#SBATCH --container-mounts="/shared path:/shared path"
#SBATCH --container-workdir=/shared
[[ "$INSIDE_CONTAINER" == yes ]] || exit 9
[[ "$SLURM_NTASKS" == 4 ]] || exit 13
[[ "$SLURM_GPUS_PER_TASK" == 1 ]] || exit 14
[[ "$SLURM_CPUS_PER_TASK" == 32 ]] || exit 15
[[ "$SLURM_MEM_PER_NODE" == 64G ]] || exit 16
[[ "$CUDA_VISIBLE_DEVICES" == 2,3 ]] || exit 17
echo container-ok
'''.replace('CPU_DIRECTIVE', cpu_directive))
    request(tmp_path, '02-native', '''#!/bin/bash
#SBATCH -c 8
[[ -z "$INSIDE_CONTAINER" ]] || exit 10
[[ "$SLURM_CPUS_PER_TASK" == 8 ]] || exit 11
[[ "$SLURM_TRES_PER_TASK" == cpu=8 ]] || exit 12
echo native-ok
''')
    result = subprocess.run([sys.executable, '-c', CONTROLLER_SOURCE.replace('"/proc"', repr(str(tmp_path / 'proc'))), str(tmp_path), '1', '0'],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    for name in ['01-container', '02-native']:
        assert json.loads((tmp_path / 'outcomes' / (name + '.json')).read_text())['exit_code'] == 0
    args = json.loads((tmp_path / 'srun-args.json').read_text())
    assert '--container-image=/images/test.sqsh' in args
    assert '--container-mounts=/shared path:/shared path' in args
    assert '--container-workdir=/shared' in args
    assert '--ntasks=1' in args
    assert '--overlap' in args
    assert '--cpus-per-task=32' in args
    assert '--mem=0' in args


def test_missing_slurm_tool_preserves_workload_exit_and_reports_cause(tmp_path):
    env = setup(tmp_path)
    request(tmp_path, 'work', '#!/bin/bash\nexit 0\n')
    result = subprocess.run([sys.executable, '-c', CONTROLLER_SOURCE, str(tmp_path), '1', '1'],
                            env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 125
    assert 'FileNotFoundError' in result.stderr and 'squeue' in result.stderr
    assert 'workload exit=0' in result.stderr
    assert not (tmp_path / 'outcomes/work.json').exists()
    diagnostic = json.loads((tmp_path / 'cleanup-failure-work.json').read_text())
    assert diagnostic == {'workload_exit_code': 0, 'workload_error': '', 'cleanup_confirmed': False}


def test_controller_header_keeps_resources_but_not_container(tmp_path):
    script = controller_script('''#!/bin/bash
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --mem=256G
#SBATCH --container-image=/images/test.sqsh
#SBATCH --container-mounts=/data:/data
#SBATCH --container-workdir=/data
''', str(tmp_path), env_setup='source /container-only/env.sh')
    assert '#SBATCH --gres=gpu:4' in script
    assert '#SBATCH --mem=256G' in script
    assert '#SBATCH --container' not in script
    assert 'source /container-only/env.sh' not in script
    assert 'command -v squeue' in script and 'command -v scancel' in script
    assert 'command -v srun' in script
    assert subprocess.run(['/bin/bash', '-n'], input=script, text=True).returncode == 0


def test_reuse_snapshot_preserves_container_of_host_launched_workload():
    from zevo.engine.run.inference_launch import effective_snapshot
    body = '#!/bin/bash\n#SBATCH --container-image=verified.sqsh\necho workload\n'
    source = {'body': body, 'sha256': hashlib.sha256(body.encode()).hexdigest()}
    headers = '#SBATCH --nodes=1\n#SBATCH --gres=gpu:4\n'
    assert effective_snapshot(source, headers, 'host_srun_v1') == source
    assert '--container-image' not in effective_snapshot(source, headers)['body']


def test_saved_stage_yield_retires_retained_allocation(tmp_path):
    env = setup(tmp_path)
    executable(tmp_path / 'bin/squeue', '#!/bin/bash\nexit 0\n')
    executable(tmp_path / 'bin/scancel', '#!/bin/bash\nexit 0\n')
    request(tmp_path, 'data-work', '#!/bin/bash\necho "$ZEVO_STAGE_RESUME_ROOT"\nexit 75\n')
    request(tmp_path, 'later-work', '#!/bin/bash\necho should-not-run\n')
    result = subprocess.run([sys.executable, '-c', CONTROLLER_SOURCE.replace('"/proc"', repr(str(tmp_path / 'proc'))),
                             str(tmp_path), '1', '0'], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == 75, result.stderr
    assert json.loads((tmp_path / 'outcomes/data-work.json').read_text())['exit_code'] == 75
    assert not (tmp_path / 'outcomes/later-work.json').exists()
    assert str(tmp_path / '.zevo-resume') in (tmp_path / 'data-work.out').read_text()
    assert '__PHASE__:data-work:starting_workload@' in (tmp_path / 'data-work.out').read_text()


def launch_function():
    """Load the actual remote launch function without starting its event loop."""
    import ast
    import shlex
    tree = ast.parse(CONTROLLER_SOURCE)
    tree.body = [node for node in tree.body if
                 isinstance(node, ast.FunctionDef) and node.name == 'workload_command'
                 or isinstance(node, ast.Assign) and any(
                     isinstance(t, ast.Name) and t.id in {'REQUEST_ENV', 'REQUEST_KEYS'}
                     for t in node.targets)]
    scope = {'shlex': shlex}
    exec(compile(tree, '<controller-launch>', 'exec'), scope)
    return scope['workload_command']


def test_native_launch_replaces_requests_and_preserves_allocation_facts(tmp_path):
    launch = launch_function()
    script = tmp_path / 'work.sbatch'
    script.write_text('''#!/bin/bash
#SBATCH --cpus-per-gpu=4 --mem-per-gpu=12G
#SBATCH -n8 --ntasks-per-node=4 --gpus-per-task=1
#SBATCH --cpu-bind=cores --gpu-bind=closest
echo workload
''')
    inherited = dict(SLURM_JOB_ID='123', SLURM_JOB_NODELIST='node[01-02]',
                     SLURM_JOB_CPUS_PER_NODE='41(x2)', CUDA_VISIBLE_DEVICES='0,1,2,3',
                     SLURM_CPUS_PER_TASK='41', SLURM_TRES_PER_TASK='cpu=32,gres/gpu=4',
                     SLURM_MEM_PER_CPU='6000', SLURM_MEM_PER_NODE='240000',
                     SLURM_GPUS='8', SLURM_GPUS_PER_NODE='4', SLURM_NPROCS='16',
                     SLURM_NTASKS_PER_SOCKET='8', SLURM_CPU_BIND_LIST='0xff',
                     SLURM_STEP_GRES='gpu:4', SLURM_TRES_BIND='gres/gpu:single:4')
    env = dict(inherited)
    assert launch(script, env) == ['bash', str(script)]
    for key in ['SLURM_JOB_ID', 'SLURM_JOB_NODELIST', 'SLURM_JOB_CPUS_PER_NODE', 'CUDA_VISIBLE_DEVICES']:
        assert env[key] == inherited[key]
    for key in ['SLURM_CPUS_PER_TASK', 'SLURM_TRES_PER_TASK', 'SLURM_MEM_PER_CPU',
                'SLURM_MEM_PER_NODE', 'SLURM_GPUS', 'SLURM_GPUS_PER_NODE',
                'SLURM_NPROCS', 'SLURM_NTASKS_PER_SOCKET', 'SLURM_CPU_BIND_LIST',
                'SLURM_STEP_GRES', 'SLURM_TRES_BIND']:
        assert key not in env
    assert env['SLURM_CPUS_PER_GPU'] == '4'
    assert env['SLURM_MEM_PER_GPU'] == '12G'
    assert env['SLURM_NTASKS'] == '8'
    assert env['SLURM_GPUS_PER_TASK'] == '1'
    assert env['SLURM_CPU_BIND'] == 'cores'
    assert env['SLURM_GPU_BIND'] == 'closest'
    assert inherited['SLURM_CPUS_PER_TASK'] == '41'


@pytest.mark.parametrize('headers', [
    '--mem=8G --mem-per-cpu=2G',
    '--mem-per-gpu=8G --mem-per-cpu=2G',
    '--cpus-per-task=4 --cpus-per-gpu=2',
    '--cpus-per-task=4 --tres-per-task=cpu=8',
    '--cpus-per-gpu=4 --tres-per-task=cpu=8',
    '--cpus-per-task=0', '--cpus-per-task',
])
def test_conflicting_script_requests_are_rejected(tmp_path, headers):
    script = tmp_path / 'bad.sbatch'
    script.write_text('#!/bin/bash\n#SBATCH ' + headers + '\necho should-not-run\n')
    with pytest.raises(ValueError):
        launch_function()(script, {})


def test_unspecified_resources_do_not_inherit_previous_stage(tmp_path):
    script = tmp_path / 'default.sbatch'
    script.write_text('#!/bin/bash\necho plain\n')
    env = {'SLURM_JOB_ID': '123', 'SLURM_MEM_PER_NODE': '240000',
           'SLURM_CPUS_PER_GPU': '8', 'SLURM_GPUS_PER_TASK': '2',
           'SLURM_NTASKS': '16', 'SLURM_GPU_BIND': 'map_gpu:0,1'}
    launch_function()(script, env)
    assert env == {'SLURM_JOB_ID': '123'}
