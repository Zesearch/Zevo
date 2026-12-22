"""Allocation lifetime must not constrain workload node count."""
from types import SimpleNamespace as NS
import os
import hashlib
import json
import subprocess
import sys

import pytest
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker

from zevo.db.models import Base, Run, Ticket, InfraInstance
from zevo.engine.run.allocation_resources import (
    GpuShape, retained_shape, planned_allocation, retained_workload_selection,
)
from zevo.engine.run.resource_planning import StageResourceSelection
from zevo.engine.run.gpu_controller import (
    CONTROLLER_SOURCE, allocation_topology_headers, submit_workload,
)


def info(gpus=8, nodes=2, ticket_id="infra-1"):
    return NS(ticket_id=ticket_id, resource_plan=NS(num_gpus=gpus, nodes=nodes,
        min_ram_gb=64, min_cpus=8, time_limit_hours=4),
        cluster=NS(workdir="/remote", env_setup="", reservation=""))


def test_shape_legacy_and_per_node_fit():
    row = NS(gpu_count=4, meta={})
    assert retained_shape(row) == GpuShape(4)
    row.meta = {"allocation_resources": GpuShape(8, 2).metadata()}
    assert retained_shape(row).contains(GpuShape(4))
    assert not retained_shape(row).contains(GpuShape(8))
    assert not retained_shape(row).contains(GpuShape(12, 3))


@pytest.mark.parametrize("stage", ["data", "train", "inference", "evaluation", "registry"])
def test_workload_uses_supported_node_subset(stage):
    selected = StageResourceSelection(stage, 4, 4, 1, 4, "estimate", "estimated")
    new = retained_workload_selection(selected, info(), stage=stage)
    assert (new.num_gpus, new.nodes) == ((8, 2) if stage == "train" else (4, 1))
    assert planned_allocation(new, info(), "per_run") == GpuShape(8, 2)
    assert planned_allocation(new, info(), "per_stage") == GpuShape(new.num_gpus, new.nodes)
    assert planned_allocation(new, info(), "per_submission") == GpuShape(new.num_gpus, new.nodes)
    assert retained_workload_selection(selected, info(), stage=stage, registered=True) is selected
    assert retained_workload_selection(selected, info(), stage=stage, requested_gpus=4) is selected
    assert retained_workload_selection(selected, info(4, 1), stage=stage).num_gpus == 4


def test_limits_and_explicit_downsize():
    selection = StageResourceSelection("train", 4, 4, 1, 4, "user instruction", "resize")
    assert planned_allocation(NS(num_gpus=4, nodes=1, resource_plan_source="user instruction"), info(), "per_run") == GpuShape(4)
    with pytest.raises(ValueError, match="maximum"):
        retained_workload_selection(selection, info(), stage="train", maximum_gpus=4)
    with pytest.raises(ValueError, match="replica"):
        retained_workload_selection(selection, info(), stage="inference", inference_gpus_per_replica=8)
    assert retained_workload_selection(selection, info(), stage="train", train_world_size_pin=4) is selection


def test_controller_acquires_full_shape_with_typed_gpus_and_combined_headers():
    body = "#!/bin/bash\n#SBATCH -N1 -n4 --gpus=a100:4 --partition=research\n#SBATCH --mem=64G\necho run\n"
    new = allocation_topology_headers(body, GpuShape(8, 2))
    assert "#SBATCH --nodes=2" in new
    assert "#SBATCH --gpus-per-node=a100:4" in new
    assert "#SBATCH --ntasks-per-node=4" in new
    assert "--partition=research" in new and "--mem=64G" in new
    assert "-N1" not in new and "--gpus=" not in new


def test_topology_headers_preserve_other_resources_and_normalize_gpu_tasks():
    body = "#!/bin/bash\n#SBATCH --gres=gpu:a100:4,shard:8 --ntasks-per-gpu=2\n"
    new = allocation_topology_headers(body, GpuShape(8, 2))
    assert "--gres=shard:8" in new
    assert "--gpus-per-node=a100:4" in new
    assert "--ntasks-per-node=8" in new
    assert "--ntasks-per-gpu" not in new


@pytest.mark.parametrize("kind", ["reuse", "grow", "shrink", "busy", "unconfirmed", "retiring", "retired"])
@pytest.mark.asyncio
async def test_reuse_or_safe_boundary_replan(tmp_path, monkeypatch, kind):
    from zevo.engine.run import remote_jobs
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    Session = async_sessionmaker(engine, expire_on_commit=False)
    commands = []
    async def ssh(_info, command, **kwargs):
        commands.append(command)
        if "squeue -h" in command:
            return {"ok": True, "stdout": "" if kind == "retired" else ("COMPLETING\n" if kind == "retiring" else "RUNNING\n")}
        if "sacct -n -X" in command:
            return {"ok": True, "stdout": "123|COMPLETED\n"}
        return {"ok": True, "stdout": "456\n" if "sbatch --parsable" in command else "123\n"}
    monkeypatch.setattr(remote_jobs, "_ssh", ssh)
    script = tmp_path / "infer.sbatch"
    script.write_text("#!/bin/bash\n#SBATCH --nodes=1\n#SBATCH --gpus=4\nexit 0\n")
    contract = NS(num_gpus=4, nodes=1, script_path=str(script), stage="inference",
        remote_script_path="/remote/infer.sh", remote_work_dir="/remote",
        stdout_path="/remote/out", stderr_path="/remote/err", resource_plan_source="run allocation")
    try:
        async with Session() as session:
            run = Run(id="run", metric="accuracy", gpu_allocation_mode="per_run", iteration_budget=2)
            old = Ticket(id="train-1", run_id="run", agent_id="train",
                         status="running" if kind == "busy" else "succeeded")
            ticket = Ticket(id="infer-1", run_id="run", agent_id="inference", status="queued")
            shape = GpuShape(4) if kind in {"grow", "busy", "unconfirmed"} else GpuShape(8, 2)
            owner = InfraInstance(id="owner", run_id="run", ticket_id=old.id, provider="cluster",
                instance_id="123", gpu_count=shape.num_gpus, meta={
                    "nodes": shape.nodes, "controller_directory": "/controller",
                    "controller_workload_launch": "host_srun_v2", "allocation_resources": shape.metadata(),
                    "allocation_plan_ticket_id": "infra-old", "scheduler_state": "COMPLETED",
                    "controller_outcome_path": "/controller/outcomes/old.json",
                    "scheduler_reason": "[workload-retained] done",
                })
            if kind in {"busy", "unconfirmed"}:
                owner.meta = {**owner.meta, "scheduler_reason": "", "scheduler_state": "RUNNING"}
            if kind == "retiring":
                owner.meta = {**owner.meta, "allocation_replan_pending": GpuShape(8, 2).metadata()}
            session.add_all([run, old, ticket, owner])
            await session.commit()
            target_info = info(4, 1) if kind == "shrink" else info()
            job, meta = await submit_workload(session, run=run, ticket=ticket, contract=contract,
                info=target_info, heartbeat_id="h2", sha256="digest")
            if kind in {"grow", "shrink", "busy", "unconfirmed", "retiring"}:
                assert job == "" and meta["scheduler_state"] == "WAITING_RESOURCES"
                assert not any("sbatch --parsable" in c for c in commands)
                if kind in {"grow", "shrink", "retiring"}:
                    assert owner.meta["allocation_replan_pending"]["num_gpus"] == target_info.resource_plan.num_gpus
                else:
                    assert "allocation_replan_pending" not in owner.meta
            else:
                assert job == ("456" if kind == "retired" else "123")
                assert meta["allocation_resources"] == GpuShape(8, 2).metadata()
                if kind == "retired":
                    assert owner.released_at is not None
                    assert "#SBATCH --nodes=2" in script.with_name("allocation-controller.sbatch").read_text()
    finally:
        await engine.dispose()


@pytest.mark.parametrize("nodes", [1, 2])
def test_multinode_launcher_restores_workload_topology(tmp_path, monkeypatch, nodes):
    # Load only the controller helpers; do not run its queue loop.
    source = CONTROLLER_SOURCE.split("last_work = time.monotonic()", 1)[0]
    monkeypatch.setattr(sys, "argv", ["controller", str(tmp_path), "0"])
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    monkeypatch.setenv("SLURM_JOB_NODELIST", "node-[1-2]")
    def run(*args, **kwargs):
        return NS(stdout="node-1\nnode-2\n", returncode=0)
    monkeypatch.setattr(subprocess, "run", run)
    # Avoid replacing pytest's process signal handlers when loading helpers.
    import signal
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    namespace = {}
    exec(source, namespace)
    script = tmp_path / "work.sbatch"
    script.write_text(f"#!/bin/bash\n#SBATCH --nodes={nodes}\n#SBATCH --gpus-per-node=4\necho work\n")
    env = dict(os.environ)
    cmd = namespace["workload_command"](script, env, GpuShape(nodes * 4, nodes).metadata())
    assert cmd[:2] == ["srun", "--overlap"]
    assert "--nodes=1" in cmd and "--gpus-per-node=4" in cmd
    restore = cmd[cmd.index("-c") + 1]
    assert f"SLURM_JOB_NUM_NODES={nodes}" in restore
    assert ("SLURM_JOB_NODELIST=node-1,node-2" if nodes == 2 else "SLURM_JOB_NODELIST=node-1 ") in restore


def test_remote_cleanup_failure_is_not_success(tmp_path, monkeypatch):
    import signal
    monkeypatch.setattr(sys, "argv", ["controller", str(tmp_path), "0"])
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "2")
    seen = []
    def run(cmd, **kwargs):
        seen.append(cmd)
        return NS(returncode=1, stderr="node-2 unreachable")
    monkeypatch.setattr(subprocess, "run", run)
    namespace = {}
    exec(CONTROLLER_SOURCE.split("last_work = time.monotonic()", 1)[0], namespace)
    assert not namespace["stop_remote_marked_workers"]("attempt")
    assert "--nodes=2" in seen[0] and "--ntasks-per-node=1" in seen[0]


@pytest.mark.parametrize("cleanup_fails", [False, True])
@pytest.mark.parametrize("single_workload", [False, True])
@pytest.mark.parametrize("workload_exit", [0, 1])
def test_controller_multinode_train_then_single_node_inference(tmp_path, cleanup_fails, single_workload, workload_exit):
    for name in ("bin", "requests", "outcomes", "cancel", "proc"):
        (tmp_path / name).mkdir()
    def executable(name, body):
        path = tmp_path / "bin" / name
        path.write_text(body)
        path.chmod(0o755)
    (tmp_path / "bin/bash").symlink_to("/bin/bash")
    executable("scontrol", "#!/bin/bash\necho node-1; echo node-2\n")
    executable("squeue", "#!/bin/bash\nexit 0\n")
    executable("srun", f'''#!{sys.executable}
import os, pathlib, subprocess, sys
args = sys.argv[1:]
root = pathlib.Path({str(tmp_path)!r})
if 'python3' in args:
    assert '--nodes=2' in args and '--ntasks=2' in args
    if {cleanup_fails!r}: sys.exit(1)
    (root / 'all-nodes-clean').touch()
    sys.exit(0)
assert '--nodes=1' in args and '--gpus-per-node=4' in args
pos = args.index('bash')
sys.exit(subprocess.call(args[pos:], env=dict(os.environ, SLURM_JOB_NUM_NODES='1',
    SLURM_JOB_NODELIST='node-1', SLURM_NNODES='1', CUDA_VISIBLE_DEVICES='0,1,2,3')))
''')
    for name, nodes in (("01-train", 2), ("02-inference", 1)):
        script = tmp_path / (name + ".sbatch")
        script.write_text(f'''#!/bin/bash
#SBATCH --nodes={nodes}
#SBATCH --gpus-per-node=4
[[ "$SLURM_JOB_NUM_NODES" == {nodes} ]] || exit 11
[[ "$SLURM_NNODES" == {nodes} ]] || exit 12
[[ "$CUDA_VISIBLE_DEVICES" == 0,1,2,3 ]] || exit 13
''' + (f'test -f "{tmp_path}/all-nodes-clean" || exit 14\n' if nodes == 1 else "") + f"exit {workload_exit}\n")
        (tmp_path / "requests" / (name + ".json")).write_text(json.dumps({
            "script": str(script), "sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "ticket_id": name, "run_id": "run", "cwd": str(tmp_path),
            "stdout": str(tmp_path / (name + ".out")), "stderr": str(tmp_path / (name + ".err")),
            "workload_resources": GpuShape(nodes * 4, nodes).metadata(),
        }))
    env = dict(os.environ, PATH=str(tmp_path / "bin"), SLURM_JOB_ID="123",
               SLURM_JOB_NUM_NODES="2", SLURM_JOB_NODELIST="node-[1-2]")
    result = subprocess.run([sys.executable, "-c", CONTROLLER_SOURCE.replace('"/proc"', repr(str(tmp_path / "proc"))),
                             str(tmp_path), "1", str(int(single_workload))], env=env, capture_output=True, text=True, timeout=10)
    if cleanup_fails:
        assert result.returncode == 125
        assert not list((tmp_path / "outcomes").iterdir())
        assert not (tmp_path / "02-inference.out").exists()
    else:
        assert result.returncode == (workload_exit if single_workload else 0), result.stderr
        for p in (tmp_path / "outcomes").iterdir():
            assert json.loads(p.read_text())["exit_code"] == workload_exit
        assert len(list((tmp_path / "outcomes").iterdir())) == (1 if single_workload else 2)
        if single_workload:
            assert not (tmp_path / "02-inference.out").exists()
