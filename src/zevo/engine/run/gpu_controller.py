"""Finite Slurm allocation controller; supports retained or single-workload allocations.

The backend alone publishes validated commands. Each command has an immutable
identity and its own outcome, so late events cannot complete a newer attempt.
The controller runs inside the allocation and owns the child process group.
"""
from __future__ import annotations

import base64
import json
import shlex
import math
import re
from pathlib import Path

# Kept stdlib-only: this program runs on the remote compute node, not the API.
CONTROLLER_SOURCE = r'''
import json, os, pathlib, shlex, signal, subprocess, sys, time
root = pathlib.Path(sys.argv[1])
idle_seconds = int(sys.argv[2])
single_workload = len(sys.argv) > 3 and sys.argv[3] == "1"
child = None
stopping = False

def stop(signum, frame):
    global stopping
    stopping = True
    if child is not None:
        try: os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError: pass

signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
def forward(signum, frame):
    if child is not None:
        try: os.killpg(child.pid, signum)
        except ProcessLookupError: pass
for sig in (signal.SIGUSR1, signal.SIGUSR2):
    signal.signal(sig, forward)

def cleanup_error(message):
    print("Zevo: cleanup: " + message, file=sys.stderr, flush=True)

# Request variables are inputs to a subsequent srun, unlike allocation facts
# (JOB_ID, JOB_NODELIST, JOB_CPUS_PER_NODE) and CUDA_VISIBLE_DEVICES.
REQUEST_ENV = {
    "cpus-per-task": "SLURM_CPUS_PER_TASK", "cpus-per-gpu": "SLURM_CPUS_PER_GPU",
    "mem": "SLURM_MEM_PER_NODE", "mem-per-cpu": "SLURM_MEM_PER_CPU",
    "mem-per-gpu": "SLURM_MEM_PER_GPU", "gpus": "SLURM_GPUS",
    "gpus-per-node": "SLURM_GPUS_PER_NODE", "gpus-per-task": "SLURM_GPUS_PER_TASK",
    "gpus-per-socket": "SLURM_GPUS_PER_SOCKET", "gres": "SLURM_GRES",
    "ntasks": "SLURM_NTASKS", "ntasks-per-node": "SLURM_NTASKS_PER_NODE",
    "ntasks-per-gpu": "SLURM_NTASKS_PER_GPU", "ntasks-per-core": "SLURM_NTASKS_PER_CORE",
    "ntasks-per-socket": "SLURM_NTASKS_PER_SOCKET", "nodes": "SLURM_NNODES",
    "cpu-bind": "SLURM_CPU_BIND", "gpu-bind": "SLURM_GPU_BIND",
    "mem-bind": "SLURM_MEM_BIND", "distribution": "SLURM_DISTRIBUTION",
    "hint": "SLURM_HINT", "threads-per-core": "SLURM_THREADS_PER_CORE",
    "tres-per-task": "SLURM_TRES_PER_TASK", "tres-bind": "SLURM_TRES_BIND",
}
REQUEST_KEYS = set(REQUEST_ENV.values()) | {
    "SLURM_NPROCS", "SLURM_STEP_GRES", "SLURM_CPU_BIND_LIST",
    "SLURM_CPU_BIND_TYPE", "SLURM_CPU_BIND_VERBOSE", "SLURM_MEM_BIND_LIST",
    "SLURM_MEM_BIND_TYPE", "SLURM_MEM_BIND_VERBOSE",
}

def workload_command(script, env, shape=None):
    allocation_nodes = int(env.get("SLURM_JOB_NUM_NODES") or env.get("SLURM_NNODES") or "1")
    allocation_nodelist = env.get("SLURM_JOB_NODELIST", "")
    options, resources = [], {}
    aliases = {"c": "cpus-per-task", "n": "ntasks", "N": "nodes", "G": "gpus"}
    for line in script.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            break
        if not stripped.startswith("#SBATCH"):
            continue
        args = shlex.split(stripped[len("#SBATCH"):], comments=True)
        i = 0
        while i < len(args):
            token = args[i]
            i += 1
            if token.startswith("--"):
                name, sep, value = token[2:].partition("=")
            elif len(token) >= 2 and token[0] == "-" and token[1] in aliases:
                name, value = aliases[token[1]], token[2:]
                sep = bool(value)
            else:
                continue
            container = name.startswith("container")
            if name not in REQUEST_ENV and not container:
                continue
            if not sep:
                if i < len(args) and not args[i].startswith("-"):
                    value = args[i]
                    i += 1
                elif container:
                    options.append("--" + name)
                    continue
                else:
                    raise ValueError("missing Slurm resource value: " + name)
            if container:
                options.append("--" + name + "=" + value)
            else:
                resources[name] = value
    if sum(k in resources for k in ("mem", "mem-per-cpu", "mem-per-gpu")) > 1:
        raise ValueError("conflicting workload memory requests")
    if "cpus-per-task" in resources and "cpus-per-gpu" in resources:
        raise ValueError("conflicting workload CPU requests")
    tres_cpu = [v.split("=", 1)[1] for v in resources.get("tres-per-task", "").split(",")
                if v.startswith("cpu=")]
    if len(tres_cpu) > 1 or (tres_cpu and "cpus-per-gpu" in resources):
        raise ValueError("conflicting workload CPU/TRES requests")
    cpus = resources.get("cpus-per-task") or (tres_cpu[0] if tres_cpu else None)
    if cpus is not None and (not cpus.isdecimal() or int(cpus) < 1):
        raise ValueError("invalid workload cpus-per-task: " + cpus)
    # Rebuild request inputs from this script, not from the first stage that
    # acquired the allocation. Unspecified resources use Slurm step defaults.
    for key in REQUEST_KEYS:
        env.pop(key, None)
    env.update({REQUEST_ENV[k]: v for k, v in resources.items()})
    if cpus is not None:
        env["SLURM_CPUS_PER_TASK"] = cpus
        tres = [v for v in env.get("SLURM_TRES_PER_TASK", "").split(",") if v]
        previous = [v for v in tres if v.startswith("cpu=")]
        if previous and previous != ["cpu=" + cpus]:
            raise ValueError("conflicting workload CPU/TRES requests")
        env["SLURM_TRES_PER_TASK"] = ",".join(
            ["cpu=" + cpus, *[v for v in tres if not v.startswith("cpu=")]])
    topology = {}
    wrapper_gpu_args = []
    if allocation_nodes > 1:
        if not shape:
            raise ValueError("multi-node controller requires a workload topology")
        nodes, total = int(shape["nodes"]), int(shape["num_gpus"])
        if nodes < 1 or nodes > allocation_nodes or total < nodes or total % nodes:
            raise ValueError("workload topology does not fit retained nodes")
        listed = subprocess.run(["scontrol", "show", "hostnames", allocation_nodelist],
                                capture_output=True, text=True, timeout=10, check=True)
        hosts = listed.stdout.split()
        if len(hosts) != allocation_nodes or len(set(hosts)) != allocation_nodes:
            raise ValueError("cannot verify the allocation node list")
        # The launcher runs on one of the selected hosts. Nested srun launches
        # the actual distributed workers; plain single-node programs never see
        # the remaining nodes as their assigned workload topology.
        topology = {"SLURM_JOB_NODELIST": ",".join(hosts[:nodes]),
                    "SLURM_NODELIST": ",".join(hosts[:nodes]),
                    "SLURM_JOB_NUM_NODES": str(nodes), "SLURM_NNODES": str(nodes)}
        env.update(topology)
        wrapper_gpu_args = ["--nodelist=" + hosts[0], "--gpus-per-node=" + str(total // nodes)]
    if not options and allocation_nodes == 1:
        return ["bash", str(script)]
    # The outer step launches one shell, not the training task topology.
    # Restore requested inputs inside that shell for nested srun, after Slurm
    # has set its own step environment. Never overwrite task/rank identities
    # or GPU visibility produced by Slurm.
    requested = {k: v for k, v in env.items() if k in REQUEST_KEYS}
    requested.update(topology)
    restore = "unset " + " ".join(sorted(REQUEST_KEYS)) + "; "
    if requested:
        restore += "export " + " ".join(k + "=" + shlex.quote(v) for k, v in sorted(requested.items())) + "; "
    restore += 'exec bash "$1"'
    # Per-task GPU counts, binding and topology belong to the inner workload.
    # The wrapper uses allocation GPUs by default; do not truncate visibility
    # to a single worker's GPU count or apply a multi-worker binding to it.
    for key in REQUEST_KEYS:
        if key != "SLURM_CPUS_PER_TASK":
            env.pop(key, None)
    if cpus is not None:
        env["SLURM_TRES_PER_TASK"] = "cpu=" + cpus
    cpu_args = ["--cpus-per-task=" + cpus] if cpus is not None else []
    # The wrapper shares the existing allocation's memory; per-worker memory
    # accounting belongs to the inner step, just like its task/GPU topology.
    return ["srun", "--overlap", "--nodes=1", "--ntasks=1", "--mem=0",
            *cpu_args, *wrapper_gpu_args, "--kill-on-bad-exit=1", *options,
            "bash", "-c", restore, "zevo-workload", str(script)]

def stop_slurm_steps():
    # srun workers can live outside the local process group, including on
    # other nodes. The controller is the sole consumer of this allocation.
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if not job_id: return True
    try:
        for attempt in range(6):
            listed = subprocess.run(["squeue", "--steps", "-h", "-j", job_id, "-o", "%i"],
                                    capture_output=True, text=True, timeout=10)
            if listed.returncode:
                cleanup_error("squeue failed (exit %s): %s" % (listed.returncode, listed.stderr.strip()))
                return False
            steps = [line.strip() for line in listed.stdout.splitlines()
                     if line.strip().startswith(job_id + ".")
                     and line.strip().split(".", 1)[1].isdigit()]
            if not steps: return True
            for step in steps:
                cancelled = subprocess.run(["scancel", "--signal=KILL", step],
                                           capture_output=True, text=True, timeout=10)
                if cancelled.returncode:
                    cleanup_error("scancel %s failed (exit %s): %s" %
                                  (step, cancelled.returncode, cancelled.stderr.strip()))
            time.sleep(1)
    except (OSError, subprocess.TimeoutExpired) as exc:
        cleanup_error("Slurm step cleanup unavailable: %s: %s" % (type(exc).__name__, exc))
        return False
    cleanup_error("Slurm steps still present after cleanup: %s" % steps)
    return False

def stop_marked_workers(attempt):
    # Detached local workers can escape a process group. They still inherit
    # this command's unique marker, which is never placed on the controller.
    if not os.path.isdir("/proc"):
        cleanup_error("/proc unavailable for worker verification")
        return not bool(os.environ.get("SLURM_JOB_ID"))
    marker = ("ZEVO_GPU_ATTEMPT=" + attempt).encode()
    for iteration in range(20):
        found = []
        for entry in os.listdir("/proc"):
            if not entry.isdigit() or int(entry) == os.getpid(): continue
            try:
                values = pathlib.Path("/proc", entry, "environ").read_bytes().split(b"\0")
                if marker in values: found.append(int(entry))
            except (OSError, PermissionError): pass
        if not found: return True
        for pid in found:
            try: os.kill(pid, signal.SIGKILL)
            except ProcessLookupError: pass
        time.sleep(0.1)
    cleanup_error("marked worker PIDs still present after SIGKILL: %s" % found)
    return False

def stop_remote_marked_workers(attempt):
    # Slurm cleans step cgroups across nodes. Also check escaped, marked
    # processes on every host before advertising this allocation as reusable.
    nodes = int(os.environ.get("SLURM_JOB_NUM_NODES") or os.environ.get("SLURM_NNODES") or "1")
    if nodes == 1:
        return True
    program = r"""
import os, pathlib, signal, sys, time
marker = ('ZEVO_GPU_ATTEMPT=' + sys.argv[1]).encode()
for _ in range(20):
    found = []
    for p in pathlib.Path('/proc').iterdir():
        if not p.name.isdigit() or int(p.name) == os.getpid(): continue
        try:
            if marker in (p / 'environ').read_bytes().split(b'\0'): found.append(int(p.name))
        except (FileNotFoundError, ProcessLookupError): pass
        except PermissionError:
            # Other users' processes are not this controller's workers.
            try:
                if p.stat().st_uid == os.getuid(): raise
            except (FileNotFoundError, ProcessLookupError): pass
    if not found: sys.exit(0)
    for pid in found:
        try: os.kill(pid, signal.SIGKILL)
        except ProcessLookupError: pass
    time.sleep(.1)
sys.exit(1)
"""
    env = {k: v for k, v in os.environ.items() if k not in REQUEST_KEYS}
    env.pop("ZEVO_GPU_ATTEMPT", None)
    try:
        checked = subprocess.run(["srun", "--overlap", "--nodes=" + str(nodes),
            "--ntasks=" + str(nodes), "--ntasks-per-node=1", "--cpus-per-task=1",
            "--gres=none", "--mem=0", "--kill-on-bad-exit=1",
            "python3", "-c", program, attempt], env=env, capture_output=True, text=True, timeout=45)
        if checked.returncode:
            cleanup_error("multi-node marked-worker check failed: " + checked.stderr.strip())
        return checked.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        cleanup_error("multi-node worker verification unavailable: " + str(exc))
        return False

last_work = time.monotonic()
while not stopping:
    if (root / "release").exists(): break
    requests = sorted((root / "requests").glob("*.json"))
    pending = [p for p in requests if not (root / "outcomes" / p.name).exists()]
    if not pending:
        if idle_seconds > 0 and time.monotonic() - last_work >= idle_seconds: break
        time.sleep(1)
        continue
    request_path = pending[0]
    request = json.loads(request_path.read_text())
    output_path = root / "outcomes" / request_path.name
    if (root / "cancel" / request_path.stem).exists():
        temporary = output_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"exit_code": 130, "error": "cancelled before execution"}))
        os.replace(temporary, output_path)
        if single_workload: sys.exit(130)
        last_work = time.monotonic()
        continue
    log_out = request["stdout"].replace("%j", os.environ.get("SLURM_JOB_ID", "local"))
    log_err = request["stderr"].replace("%j", os.environ.get("SLURM_JOB_ID", "local"))
    rc = 125
    error = ""
    try:
        import hashlib
        script = pathlib.Path(request["script"])
        if hashlib.sha256(script.read_bytes()).hexdigest() != request["sha256"]:
            raise ValueError("workload script changed after validation")
        env = dict(os.environ, ZEVO_TICKET_ID=request["ticket_id"], ZEVO_RUN_ID=request["run_id"],
                   ZEVO_GPU_ATTEMPT=request_path.stem)
        work = pathlib.Path(request["cwd"])
        ticket_root = work.parent if work.name.startswith("attempt-") and work.parent.name == request["ticket_id"] else work
        env["ZEVO_STAGE_RESUME_ROOT"] = str(ticket_root / ".zevo-resume")
        with open(log_out, "a") as out, open(log_err, "a") as err:
            print("__ATTEMPT__:%s:%s@%s" % (request["ticket_id"], request_path.stem, time.time()), file=out, flush=True)
            print("__PHASE__:%s:starting_workload@%s" % (request["ticket_id"], time.time()), file=out, flush=True)
            child = subprocess.Popen(workload_command(script, env, request.get("workload_resources")), cwd=request["cwd"],
                                     env=env, stdout=out, stderr=err, start_new_session=True)
            while child.poll() is None:
                if stopping or (root / "cancel" / request_path.stem).exists():
                    try: os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try: os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                time.sleep(0.2)
            rc = child.returncode
    except Exception as exc:
        error = str(exc)
    finally:
        if child is not None:
            # Background workers must not outlive the attempt, even on success.
            try: os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()
            child = None
    if (not stop_slurm_steps() or not stop_marked_workers(request_path.stem)
            or not stop_remote_marked_workers(request_path.stem)):
        # Do not publish a reusable outcome if remote workers might survive.
        # Ending the batch job makes Slurm release the entire allocation.
        diagnostic = root / ("cleanup-failure-" + request_path.name)
        diagnostic.write_text(json.dumps({"workload_exit_code": rc, "workload_error": error,
                                          "cleanup_confirmed": False}))
        print("Zevo: worker cleanup unconfirmed; workload exit=%s; ending allocation" % rc,
              file=sys.stderr, flush=True)
        sys.exit(125)
    temporary = output_path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"exit_code": rc, "error": error}))
    os.replace(temporary, output_path)
    if single_workload or rc == 75:
        sys.exit(rc if 0 <= rc <= 255 else 1)
    last_work = time.monotonic()
'''


def upload_text_command(path: str, content: str) -> str:
    """Atomically publish a small backend-owned file without shell interpolation."""
    encoded = base64.b64encode(content.encode()).decode()
    script = (
        "import base64,os,pathlib;os.umask(0o077);"
        f"p=pathlib.Path({path!r});p.parent.mkdir(parents=True,exist_ok=True);"
        "t=p.with_name(p.name+'.tmp');"
        f"t.write_bytes(base64.b64decode({encoded!r}));os.replace(t,p)"
    )
    return "python3 -c " + shlex.quote(script)


async def read_controller_headers(info, directory):
    """Read complete allocation directives, never a truncated script prefix."""
    from zevo.engine.run.remote_jobs import _ssh
    response = await _ssh(info, "sed -n '/^#SBATCH/p' " + shlex.quote(directory + "/controller.sbatch"),
                          timeout_seconds=30, stdout_limit=65536)
    if not response.get("ok") or response.get("stdout_truncated"):
        return None
    return response.get("stdout", "")


def allocation_topology_headers(body, shape):
    """Acquire the envelope, even when the first workload uses fewer nodes.

    Keep placement/account/container and CPU/RAM directives. Preserve the
    workload's per-node task count; replace only allocation GPU/node requests.
    Parse combined and short SBATCH options, not just one-option-per-line files.
    """
    remove = {"nodes", "ntasks", "ntasks-per-node", "ntasks-per-gpu", "gpus", "gpus-per-node", "gpus-per-task", "gpus-per-socket", "gres"}
    topology = {}
    gpu_type = re.search(r"(?:--gres[= ]gpu:|--gpus(?:-per-node|-per-task)?[= ])([A-Za-z][\w-]*):\d+", body)
    lines = []
    for line in body.splitlines():
        if not line.startswith("#SBATCH"):
            lines.append(line)
            continue
        tokens = shlex.split(line[len("#SBATCH"):], comments=True)
        kept = []
        changed = False
        i = 0
        while i < len(tokens):
            token = tokens[i]
            name = token[2:].split("=", 1)[0] if token.startswith("--") else ""
            short = len(token) >= 2 and token[:2] in {"-N", "-G", "-n"}
            if name in remove or short:
                changed = True
                key = {"-N": "nodes", "-n": "ntasks", "-G": "gpus"}.get(token[:2], name)
                value = token.split("=", 1)[1] if "=" in token else (token[2:] if short else "")
                if (token.startswith("--") and "=" not in token) or (short and len(token) == 2):
                    i += 1
                    value = tokens[i]
                topology[key] = value
                if key == "gres":
                    other_resources = [item for item in value.split(",")
                                       if item.split(":", 1)[0] != "gpu"]
                    if other_resources:
                        kept.append("--gres=" + ",".join(other_resources))
            else:
                kept.append(token)
            i += 1
        if kept:
            def render(token):
                if token.startswith("--") and "=" in token:
                    key, value = token.split("=", 1)
                    return key + "=" + shlex.quote(value)
                return shlex.quote(token)
            lines.append("#SBATCH " + " ".join(map(render, kept)) if changed else line)
    typed = (gpu_type[1] + ":") if gpu_type else ""
    original_nodes = int(topology.get("nodes", "1"))
    tasks_per_node = int(topology.get("ntasks-per-node") or
                         (int(topology["ntasks-per-gpu"]) * shape.gpus_per_node
                          if "ntasks-per-gpu" in topology else
                          math.ceil(int(topology.get("ntasks", "1")) / original_nodes)))
    lines[1:1] = [f"#SBATCH --nodes={shape.nodes}",
                  f"#SBATCH --ntasks-per-node={tasks_per_node}",
                  f"#SBATCH --gpus-per-node={typed}{shape.gpus_per_node}"]
    return "\n".join(lines) + "\n"


def controller_script(stage_script: str, directory: str, *, idle_seconds: int = 1800, single_workload: bool = False, env_setup: str = "") -> str:
    """Run the controller on the host; container directives belong to each step."""
    from zevo.engine.run.remote_jobs import _slurm_cli_bootstrap_command

    directives = [line for line in stage_script.splitlines() if line.startswith("#SBATCH")
                  and not re.match(r"#SBATCH\s+--container", line)]
    containerized = bool(re.search(r"^#SBATCH\s+--container", stage_script, re.M))
    # Container-specific setup can reference paths that are unavailable on the
    # host. The original workload script still executes that setup in its step.
    controller_setup = "" if containerized else env_setup
    bootstrap = _slurm_cli_bootstrap_command()
    encoded = base64.b64encode(CONTROLLER_SOURCE.encode()).decode()
    program = f"import base64;exec(base64.b64decode({encoded!r}))"
    return "\n".join([
        "#!/bin/bash", *directives, "set -e", controller_setup,
        "command -v python3 >/dev/null || { echo 'allocation controller requires python3 after env_setup' >&2; exit 127; }",
        bootstrap,
        "command -v srun >/dev/null || { echo 'allocation controller requires host srun' >&2; exit 127; }",
        "command -v scontrol >/dev/null || { echo 'allocation controller requires host scontrol' >&2; exit 127; }",
        "exec python3 -c " + shlex.quote(program) + " " + shlex.quote(directory)
        + " " + str(idle_seconds) + " " + str(int(single_workload)), "",
    ])


def request_command(*, directory: str, request_id: str, script: str, sha256: str,
                    ticket_id: str, run_id: str, cwd: str, stdout: str, stderr: str,
                    workload_resources=None) -> str:
    payload = dict(script=script, sha256=sha256, ticket_id=ticket_id, run_id=run_id,
                   cwd=cwd, stdout=stdout, stderr=stderr)
    if workload_resources is not None:
        payload["workload_resources"] = workload_resources
    root = shlex.quote(directory)
    return (
        f"mkdir -p {root}/requests {root}/outcomes {root}/cancel && "
        + upload_text_command(f"{directory}/requests/{request_id}.json", json.dumps(payload))
    )


def is_continuous_optimization(run) -> bool:
    """An unlimited iteration budget is not a finite two-iteration plan."""
    return (getattr(run, "mode", "full_pipeline") in
            {"full_pipeline", "customized_pipeline", "auto"}
            and int(getattr(run, "iteration_budget", 0) or 0) == 0)


def run_walltime_plan(plan, user_limit_hours=0, *, continuous=False,
                      remaining_runtime_hours=None):
    """Choose a verified ceiling for open-ended runs, an estimate for finite work.

    A positive user limit with zero remaining budget is exhausted, not unlimited.
    Callers supplying a user limit must compute remaining time at submission.
    """
    estimate = getattr(plan, "estimated_run_hours", None)
    buffer = getattr(plan, "runtime_buffer_hours", None)
    legacy = estimate is None
    if legacy:
        estimate, buffer = float(plan.time_limit_hours), 0.0
    elif buffer is None:
        buffer = estimate * 0.25
    platform_cap = getattr(plan, "platform_max_runtime_hours", None)
    evidence = getattr(plan, "platform_runtime_limit_evidence", "")
    if platform_cap is not None and (not math.isfinite(platform_cap) or platform_cap <= 0):
        raise ValueError("platform walltime limit must be finite and positive")
    remaining = None
    if user_limit_hours > 0:
        remaining = user_limit_hours if remaining_runtime_hours is None else remaining_runtime_hours
        if not math.isfinite(remaining) or remaining <= 0:
            raise ValueError("Run runtime budget is exhausted; cannot request another allocation")
        remaining = min(remaining, user_limit_hours)
    if continuous:
        if platform_cap is None or not str(evidence).strip():
            raise ValueError("continuous optimization requires a verified finite partition/QoS/account walltime limit; refresh Infrastructure discovery")
        requested = platform_cap
        policy = "continuous_platform_limit"
    else:
        requested = estimate + buffer
        policy = "finite_estimate_with_buffer"
    if requested <= 0 or not math.isfinite(requested):
        raise ValueError("a finite positive allocation duration is required")
    caps = [v for v in (platform_cap, remaining) if v is not None]
    minutes = math.ceil(requested * 60)
    if caps:
        minutes = min(minutes, math.floor(min(caps) * 60))
    if minutes < 1:
        raise ValueError("runtime cap is below Slurm's one-minute request precision")
    return dict(policy=policy, estimated_run_hours=estimate, runtime_buffer_hours=buffer,
                platform_max_runtime_hours=platform_cap, user_max_runtime_hours=user_limit_hours,
                remaining_runtime_hours=remaining, requested_minutes=minutes,
                legacy_runtime_plan=legacy,
                estimate_evidence=getattr(plan, "runtime_estimate_evidence", ""),
                platform_limit_evidence=evidence)


_TERMINAL_ALLOCATION_STATES = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
})


async def _retained_allocation_state(info, job_id: str) -> str:
    """Require positive scheduler evidence before replacing an allocation.

    Slurm removes finished jobs from slurmctld after MinJobAge. An exact
    squeue lookup then fails rather than returning an empty queue; accounting
    still records the terminal allocation. Transport failures are not absence.
    """
    from zevo.engine.run.remote_jobs import (
        _ssh, _slurm_cli_bootstrap_command, _slurm_login_command,
    )

    if not re.fullmatch(r"[0-9]+", job_id):
        raise ValueError("cannot verify the retained allocation: invalid stored job ID")
    bootstrap = _slurm_cli_bootstrap_command(
        info.cluster.env_setup, required=("squeue", "sacct"),
    )
    queued = await _ssh(info, _slurm_login_command(
        bootstrap + f"squeue -h -j {shlex.quote(job_id)} -o '%T'"))
    if not queued.get("ok"):
        # Match the Slurm diagnostic, not a generic SSH/permission error.
        missing = any(line.strip() == "slurm_load_jobs error: Invalid job id specified"
                      for line in str(queued.get("error", "")).splitlines())
        if not missing:
            raise ValueError("cannot verify the retained allocation: " + str(queued.get("error", "")))
    elif queued.get("stdout", "").strip():
        return queued["stdout"].strip().upper()

    accounting = await _ssh(info, _slurm_login_command(
        bootstrap + f"sacct -n -X -j {shlex.quote(job_id)} --format=JobIDRaw,State%40 -P"))
    if not accounting.get("ok"):
        raise ValueError("cannot verify the retained allocation: accounting lookup failed: "
                         + str(accounting.get("error", "")))
    states = set()
    for line in accounting.get("stdout", "").splitlines():
        columns = line.strip().split("|")
        if len(columns) >= 2 and columns[0].strip() == job_id and columns[1].strip():
            # CANCELLED may include 'by UID'. Ignore step rows and other jobs.
            states.add(columns[1].strip().split()[0].upper())
    if len(states) != 1:
        raise ValueError("cannot verify the retained allocation: accounting has no unambiguous job state")
    return states.pop()


def _checkpoint_allocation_handoff(run, ticket, consumer, train):
    """Only the verified checkpoint's own Inference may borrow a yielded Train GPU."""
    meta = consumer.meta or {}
    key = meta.get("checkpoint_yield")
    request = (ticket.payload or {}).get("mid_training_checkpoint") or {}
    stage = (run.lifecycle or {}).get("adaptive_checkpoints", {}).get(key, {})
    return bool(
        key and ticket.agent_id in {"inference", "evaluation"}
        and train is not None and train.agent_id == "train"
        and train.status == "waiting_external"
        and train.run_id == run.id and consumer.run_id == run.id
        and request.get("request_id") == key
        and request.get("ticket_id") == train.id == consumer.ticket_id
        and stage.get("request") == request
        and stage.get("job_row_id") == consumer.id
        and stage.get("inference_ticket_id" if ticket.agent_id == "inference" else "evaluation_ticket_id") == ticket.id
        and not stage.get("resume_queued") and not meta.get("checkpoint_resume")
        and meta.get("scheduler_state") == "COMPLETED"
    )


async def checkpoint_execution(session, run, ticket):
    """Resolve the checkpoint's exact execution, even after workload cleanup.

    released_at on an execution alias does not release its allocation owner.
    Never substitute an older checkpoint or an arbitrary Train execution.
    """
    from zevo.db import InfraInstance, Ticket
    request = (ticket.payload or {}).get("mid_training_checkpoint") or {}
    stage = (run.lifecycle or {}).get("adaptive_checkpoints", {}).get(request.get("request_id"), {})
    row = await session.get(InfraInstance, stage["job_row_id"]) if stage.get("job_row_id") else None
    train = await session.get(Ticket, row.ticket_id) if row else None
    return row if row and _checkpoint_allocation_handoff(run, ticket, row, train) else None


def _workload_cleanup_confirmed(row):
    """A retained allocation can outlive its workload, including a failed one.

    The reconciler emits these reasons only after reading the controller's
    outcome, which is published after child/Slurm-step cleanup. A terminal
    status alone is not evidence that a retained allocation is safe to reuse.
    Stage ordering and checkpoint authorization remain separate admission gates.
    """
    meta = row.meta or {}
    return bool(
        meta.get("scheduler_state") in _TERMINAL_ALLOCATION_STATES
        and meta.get("controller_outcome_path")
        and str(meta.get("scheduler_reason") or "").startswith(
            ("[workload-retained]", "[workload-released]"))
    )


async def submit_workload(session, *, run, ticket, contract, info, heartbeat_id, sha256, publication=None, continuation=None):
    """Reuse a healthy owned allocation or submit one finite controller job."""
    from sqlalchemy import select
    from zevo.db import InfraInstance, Run, Ticket
    from zevo.engine.run.remote_jobs import _ssh, _slurm_cli_bootstrap_command, _slurm_login_command
    from zevo.engine.run.allocation_resources import GpuShape, planned_allocation, retained_shape

    workload_shape = GpuShape(contract.num_gpus, contract.nodes)
    desired_shape = planned_allocation(contract, info, run.gpu_allocation_mode)

    # Serialize publication inside one Run, including two concurrently ready stages.
    await session.execute(select(Run).where(Run.id == run.id).with_for_update())
    from zevo.engine.run.stage_queue import blocking_stage, waiting_submission
    blocker = await blocking_stage(session, run, ticket)
    if blocker is not None:
        return waiting_submission(blocker=blocker, contract=contract, info=info,
            heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
    candidates = list((await session.execute(select(InfraInstance).where(
        InfraInstance.run_id == run.id, InfraInstance.provider == "cluster",
        InfraInstance.instance_id != "", InfraInstance.released_at.is_(None),
    ).order_by(InfraInstance.created_at.desc()))).scalars().all())
    active_consumers = list((await session.execute(
        select(InfraInstance).join(Ticket, Ticket.id == InfraInstance.ticket_id).where(
            InfraInstance.run_id == run.id, InfraInstance.provider == "cluster",
            # A ticket can remain active across repair/collect activations after
            # its previous workload has been released. Only live resource claims
            # can block another stage from using the retained allocation.
            InfraInstance.released_at.is_(None),
            Ticket.id != ticket.id,
            Ticket.status.notin_(["succeeded", "degraded", "failed", "cancelled", "skipped"]),
        ).order_by(InfraInstance.created_at.desc())
    )).scalars().all())
    checkpoint = await checkpoint_execution(session, run, ticket)
    from zevo.engine.run.lifecycle import aware
    owner = None
    for row in candidates:
        meta = dict(row.meta or {})
        if not meta.get("controller_directory") or meta.get("allocation_owner_row_id"):
            continue
        if run.gpu_allocation_mode != "per_run" and row.ticket_id != ticket.id:
            continue
        from zevo.engine.run.resource_recovery import KEY as resource_handoffs_key
        if any(event.get("owner_id") == row.id and event.get("kind") == "continuation"
               and event.get("phase") != "resumed"
               for event in (run.lifecycle or {}).get(resource_handoffs_key, {}).values()):
            # Retirement is already decided. Do not lend this allocation to
            # another stage while the scheduler is confirming its release.
            return waiting_submission(blocker=ticket, contract=contract, info=info,
                heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
        state = await _retained_allocation_state(info, row.instance_id)
        if run.gpu_allocation_mode == "per_submission" and state not in _TERMINAL_ALLOCATION_STATES:
            if state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING", "SUSPENDED"}:
                return waiting_submission(blocker=ticket, contract=contract, info=info,
                    heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
            raise ValueError("cannot verify the previous submission allocation: " + state)
        if state in _TERMINAL_ALLOCATION_STATES:
            # The provider no longer owns the allocation. It is safe to replace it.
            from datetime import datetime, timezone
            row.released_at = datetime.now(timezone.utc)
            row.release_reason = "retained allocation no longer live in Slurm"
            row.status = "released"
            continue
        if state == "COMPLETING" or (
            meta.get("allocation_replan_pending") and state in {"RUNNING", "PENDING", "CONFIGURING"}
        ):
            # Retirement was requested, not confirmed. Never publish another
            # workload or turn a normal draining interval into a stage failure.
            # Slurm also drains naturally at the wall-time limit, without a
            # Zevo replan marker. Keep polling until termination is confirmed.
            return waiting_submission(blocker=ticket, contract=contract, info=info,
                heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
        if state not in {"RUNNING", "PENDING", "CONFIGURING"}:
            raise ValueError("cannot verify the retained allocation: allocation is not reusable or terminal: " + state)
        if getattr(info.cluster, "reservation", ""):
            from zevo.engine.run.slurm_reservation import script_reservations
            headers = meta.get("controller_script_snapshot") or await read_controller_headers(info, meta["controller_directory"])
            if script_reservations(headers or "") != [info.cluster.reservation]:
                raise ValueError("retained allocation does not match the configured Slurm reservation")
        capacity = retained_shape(row)
        if (capacity.nodes > 1 and capacity != workload_shape
                and meta.get("controller_workload_launch") != "host_srun_v2"):
            raise ValueError("legacy multi-node controller cannot safely lend node subsets; replace the allocation")
        # No concurrent commands on one set of GPUs. Keep waits in the backend
        # until the current stage (including repair and collect) has settled.
        for consumer in active_consumers:
            if (consumer.meta or {}).get("controller_directory") != meta["controller_directory"]:
                continue
            train = await session.get(Ticket, consumer.ticket_id)
            # Allocation ownership is not workload occupancy. Admission above
            # still preserves the stage's turn (including repair/collect and
            # checkpoint handoff), even after its old process has exited.
            checkpoint_matches = (
                checkpoint is None or checkpoint.ticket_id != consumer.ticket_id or (
                    ((checkpoint.meta or {}).get("allocation_owner_row_id") or checkpoint.id) == row.id
                    and checkpoint.instance_id == row.instance_id
                    and (checkpoint.meta or {}).get("controller_directory") == meta["controller_directory"]
                    and aware(consumer.created_at) <= aware(checkpoint.created_at)
                )
            )
            if checkpoint_matches and _workload_cleanup_confirmed(consumer):
                continue
            if run.gpu_allocation_mode == "per_run":
                return waiting_submission(blocker=train, contract=contract, info=info,
                    heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
            raise ValueError("retained allocation is busy with another stage")
        # A newly published plan may change capacity, not just lifetime. Never
        # resize in place or kill a live workload. In particular, ticket status
        # alone is insufficient evidence that its processes have been reaped.
        plan_changed = bool(meta.get("allocation_plan_ticket_id") and
                            meta["allocation_plan_ticket_id"] != getattr(info, "ticket_id", ""))
        explicit_resize = getattr(contract, "resource_plan_source", "") == "user instruction"
        needs_resize = (not capacity.contains(workload_shape)
                        or not capacity.contains(desired_shape)
                        or ((plan_changed or explicit_resize) and capacity != desired_shape))
        if needs_resize or meta.get("allocation_replan_pending"):
            claims = [r for r in candidates if
                      (r.meta or {}).get("controller_directory") == meta["controller_directory"]]
            if any(not _workload_cleanup_confirmed(r) for r in claims):
                return waiting_submission(blocker=ticket, contract=contract, info=info,
                    heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
            if state != "RUNNING":
                raise ValueError("allocation resize requires an idle running allocation or an explicit restart instruction")
            if publication is not None:
                publication["attempted"] = True
            release = await _ssh(info, upload_text_command(meta["controller_directory"] + "/release", "resource replan"))
            if not release.get("ok"):
                raise ValueError("could not release idle allocation for resource replan")
            row.meta = {**meta, "allocation_replan_pending": desired_shape.metadata()}
            return waiting_submission(blocker=ticket, contract=contract, info=info,
                heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
        if continuation and continuation.get("source_job_id") == row.instance_id:
            # The worker already yielded for walltime. Do not send it back into
            # the same exhausted window. Release this idle owned controller;
            # keep its row live until the watcher confirms actual termination.
            # active_consumers was checked above, so no other stage is killed.
            if publication is not None:
                publication["attempted"] = True
            release = await _ssh(info, upload_text_command(meta["controller_directory"] + "/release", "walltime continuation"))
            if not release.get("ok"):
                raise ValueError("could not release exhausted allocation for continuation")
            # Compatibility for already-prepared submissions: release is only
            # a request, not proof that Slurm has returned the old GPUs. Keep
            # this submission in the engine queue until terminal confirmation.
            return waiting_submission(blocker=ticket, contract=contract, info=info,
                heartbeat_id=heartbeat_id, sha256=sha256, continuation=continuation)
        owner = row
        break
    directory = ((owner.meta or {})["controller_directory"] if owner is not None
                 else str(Path(info.cluster.workdir) / ".zevo-allocations" / heartbeat_id))
    outcome = f"{directory}/outcomes/{heartbeat_id}.json"
    publish = request_command(directory=directory, request_id=heartbeat_id,
                              script=contract.remote_script_path, sha256=sha256,
                              ticket_id=ticket.id, run_id=run.id, cwd=contract.remote_work_dir,
                              stdout=contract.stdout_path, stderr=contract.stderr_path,
                              workload_resources=workload_shape.metadata())
    remote_script = shlex.quote(contract.remote_script_path)
    verify = (f"test -s {remote_script} && test \"$(sha256sum {remote_script} | awk '{{print $1}}')\" = "
              + shlex.quote(sha256) + " && ")
    publish = verify + publish
    walltime = dict((owner.meta or {}).get("allocation_walltime") or {}) if owner else {}
    if owner is None:
        wrapper_path = directory + "/controller.sbatch"
        body = Path(contract.script_path).read_text()
        from zevo.engine.run.slurm_reservation import apply_reservation
        body = apply_reservation(body, getattr(info.cluster, "reservation", ""))
        if run.gpu_allocation_mode == "per_run":
            # The initial Data/Inference stage can need far less RAM and time
            # than Train. Allocate the validated train envelope from the start.
            plan = info.resource_plan
            def directive(name, default):
                match = re.search(r"^#SBATCH\s+--" + name + r"(?:=|\s+)(\S+)", body, re.M)
                return match.group(1) if match else default
            tasks = max(1, int(directive("ntasks-per-node", "1")))
            original_cpus = max(1, int(directive("cpus-per-task", "1")))
            def gib(value):
                match = re.fullmatch(r"([0-9.]+)([KMGT]?)", value.upper())
                if not match:
                    raise ValueError("unsupported Slurm memory unit in run allocation")
                amount, unit = match.groups()
                return float(amount) * {"K": 1 / 1024**2, "M": 1 / 1024, "": 1 / 1024, "G": 1, "T": 1024}[unit]
            requested_ram = max(gib(directive("mem", "0")),
                                gib(directive("mem-per-cpu", "0")) * tasks * original_cpus)
            memory_gib = max(plan.min_ram_gb, math.ceil(requested_ram))
            cpus_per_task = max(original_cpus, math.ceil(plan.min_cpus / tasks))
            body = re.sub(r"^#SBATCH\s+(?:--(?:mem|mem-per-cpu|cpus-per-task|time)(?:=|\s+)|-[ct]\s*).*\n?", "", body, flags=re.M)
            remaining = None
            if run.max_runtime_hours > 0:
                from zevo.engine.cost.budget import snapshot_for_run
                budget = await snapshot_for_run(session, run.id)
                remaining = budget.remaining_runtime_hours
            walltime = run_walltime_plan(
                plan, run.max_runtime_hours,
                continuous=is_continuous_optimization(run),
                remaining_runtime_hours=remaining,
            )
            envelope = (f"#SBATCH --mem={memory_gib}G\n"
                        f"#SBATCH --cpus-per-task={cpus_per_task}\n"
                        f"#SBATCH --time={walltime['requested_minutes']}\n")
            body = "#!/bin/bash\n" + envelope + body
        if desired_shape != workload_shape:
            body = allocation_topology_headers(body, desired_shape)
        wrapper = controller_script(body, directory,
                                    idle_seconds=0 if run.gpu_allocation_mode == "per_run" else 1800,
                                    single_workload=run.gpu_allocation_mode == "per_submission",
                                    env_setup=info.cluster.env_setup)
        Path(contract.script_path).with_name("allocation-controller.sbatch").write_text(wrapper)
        command = publish + " && " + upload_text_command(wrapper_path, wrapper)
        command += " && " + _slurm_cli_bootstrap_command(info.cluster.env_setup, required=("sbatch", "squeue", "sacct", "scancel")) + "sbatch --parsable -- " + shlex.quote(wrapper_path)
    else:
        command = publish + " && printf '%s\\n' " + shlex.quote(owner.instance_id)
    if owner is not None:
        controller_body = (owner.meta or {}).get("controller_script_snapshot", "")
        if not controller_body:
            controller_body = await read_controller_headers(info, directory) or ""
    else:
        controller_body = wrapper
    # Force retirement writes before any external side effect. A deadlock here
    # is safely retryable; after publishing, an SSH failure is ambiguous.
    await session.flush()
    if publication is not None:
        publication["attempted"] = True
    result = await _ssh(info, _slurm_login_command(command), timeout_seconds=30)
    if not result.get("ok"):
        raise ValueError("controller submission failed: " + str(result.get("error") or result.get("stdout")))
    job_id = result.get("stdout", "").strip().splitlines()[-1].split(";", 1)[0]
    if not job_id.isdecimal():
        raise ValueError(f"controller returned invalid job id: {job_id!r}")
    return job_id, {
        "controller_script_snapshot": "\n".join(line for line in controller_body.splitlines() if line.startswith("#SBATCH")),
        "controller_workload_launch": ((owner.meta or {}).get("controller_workload_launch", "legacy_bash")
                                       if owner is not None else "host_srun_v2"),
        "allocation_resources": (retained_shape(owner) if owner is not None else desired_shape).metadata(),
        "allocation_plan_ticket_id": ((owner.meta or {}).get("allocation_plan_ticket_id", "")
                                      if owner is not None else getattr(info, "ticket_id", "")),
        "allocation_walltime": walltime,
        "controller_directory": directory,
        "controller_outcome_path": outcome,
        "controller_request_id": heartbeat_id,
        "allocation_owner_row_id": owner.id if owner is not None else "",
        "allocation_owner_ticket_id": owner.ticket_id if owner is not None else ticket.id,
        "gpu_allocation_mode": run.gpu_allocation_mode or "per_stage",
    }
