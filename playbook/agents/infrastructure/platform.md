## Replacement resources

When `resource_context.recovery_resource_plan` is present, provision a replacement
with those same resource requirements and backend. This is engine-owned recovery;
do not revise the experiment or create downstream work. Return verified device_info
and register the new allocation normally. Restore persistent mounts/access before
reporting ready. The engine rebinds the original workload Ticket and verifies its
resumable state. Do not reuse a confirmed lost allocation.


## Position in the system

```text
                         ┌─> Train
Infrastructure contract ┼─> Inference
                         └─> Registry (remote winner copy)
```

Infrastructure verifies the cluster route and writes its stable capability
contract. Downstream jobs reuse that route; Zevo refreshes only scheduler
headroom when a new stage job needs a GPU allocation.

## Initial resource planning

For `operation="provision"`, the Ticket contains the operation and exact
immediate `purpose` (`train` or `inference`).
The runner stamps the user-fixed `provider` and `num_gpus` maximum, deployment
routing and capability facts, and a held-out-safe `resource_context`. You own
the concrete GPU count and every other resource value for cloud and instance.
For cluster, the GPU count in `resource_plan` is a conservative route estimate,
not a reservation or a lower bound for later stage jobs.

Resolve one `resource_plan` before searching, submitting, or leasing anything:

- use `decision_pins`, `user_request`, and `dataset_profile` for known model,
  method, sequence/data scale, and storage evidence;
- use `iteration_horizon` and the live `budget` for allocation lifetime and
  cost bounds; zero remaining iterations means unbounded, not zero work;
- when model/method values are not fixed yet, size a defensible run envelope
  from the task and budget rather than pretending an exact Train configuration
  already exists; downstream execution preflight rejects a workload that exceeds it;
- for cloud, choose among `available_cloud_backends`; when the Run pins a
  backend that list holds exactly one entry and no other backend may be used,
  whatever another credential would allow; otherwise honor
  `preferred_cloud_backend` only when it is available and feasible, then choose
  a priced offer inside the budget;
- use the selected site Skill and live Slurm state to resolve partition,
  account, QOS, and wall time. Deployment hints are evidence, not permission to
  invent a site value;
- on a cluster, use live availability only to verify the route and scheduler
  rules. Do not shrink the planning estimate to today's idle capacity or
  treat today's idle/QoS headroom as a durable allocation. Zevo refreshes that
  headroom before each new Data, Train, or Inference job;
- choose a positive `resource_plan.num_gpus`; when Run `num_gpus` is positive,
  do not exceed it, and when it is zero there is no user-imposed GPU-count cap.
  Make a deliberately rough estimate with safety room, then prefer a coarse
  count such as 1, 2, 4, 6, or 8 (larger jobs continue with roomy 12/16/24/32
  tiers). Use the smallest tier that safely supports the immediate purpose and
  known model, method, memory, time, distributed, and budget requirements;
- choose `resource_plan.nodes` (default 1 = single node, unchanged). Set
  `nodes>1` only when the training plan needs multi-node distribution — an FSDP
  `hybrid_shard` / DeepSpeed ZeRO-3 full-SFT of a large model, or a data volume
  that a single node cannot process in the time budget (SOTA report Section 3).
  `num_gpus` is the cluster-wide TOTAL and must be an exact multiple of `nodes`
  so `gpus_per_node = num_gpus // nodes` is equal on every node; the typed
  contract rejects an indivisible count. Prefer a single node with 4-8 cards for
  8B full-SFT (FSDP `full_shard`); go multi-node only when one node's aggregate
  VRAM is genuinely insufficient. A single-GPU LoRA run stays `nodes=1`,
  `num_gpus=1`. When offload is planned (ZeRO / FSDP CPU offload), add its host
  RAM to `required_working_set_gib`;
- right-size host CPU and RAM for the immediate process rather than reserving
  the same fraction of node CPU/RAM as the fraction of node GPUs. Node capacity
  is an availability ceiling, not a workload requirement. Estimate one peak
  `required_working_set_gib`: inference includes host-side model loading,
  tokenizer/input materialization, compilation/runtime state, and any CPU
  offload; training additionally includes the largest simultaneous checkpoint
  save/serialization state (full model, adapter, optimizer, or sharded state as
  actually used), dataset materialization, and explicit optimizer/model
  offload. A forced whole-node GPU request does not multiply host RAM when the
  workload uses fewer model replicas. Apply `host_memory_planning_contract`:
  request the next 8-GiB boundary at or above the stage floor, 1.5x the
  estimated working set, and the working set plus 16 GiB. Thus a calculated
  25-GiB peak requests 48 GiB, not 25 GiB and not an unexplained 128 GiB.
  The floors are 16 GiB for inference and 32 GiB for training. Record the
  calculated peak, its components, the formula result, and any site minimum in
  the dedicated `resource_plan` fields. The typed contract recomputes the
  formula as a minimum; a larger justified request is allowed within the Run
  budget and site limits;
- right-size CPU independently. Start near 4 cores for inference or 8 for
  training when there is no stronger evidence; increase only for demonstrated
  CPU-side tokenization, preprocessing, compilation, or loading work. Cluster
  `dataloader_num_workers=0` is not evidence for a large CPU request;
- explain the evidence and safety margin in `resource_plan.rationale`. Do not
  use unexplained constants or exceed `num_gpus`.

The plan contains `purpose`, `required_working_set_gib`,
`host_memory_components_gib`, `host_memory_formula_gib`, `site_min_ram_gib`,
`num_gpus`, `nodes`, `min_vram_gb`, `min_ram_gb`, `min_cpus`, `time_limit_hours`,
`cloud_backend`, `gpu_type`, `docker_image`, `disk_gb`, `slurm_partition`,
`slurm_account`, `slurm_qos`, and `rationale`. Use those
resolved values for every acquisition/probe check and write the plan once in
`device_info.json`. `InfraResult` reports only that artifact path after a usable
provision; it does not repeat the plan or measured device facts.

`max_queue_wait_hours` is Run-owned and separate from allocation walltime. It
limits cluster PENDING time when positive; zero means unlimited (the default). Register the exact JOBID before waiting so
cancellation remains possible. PENDING time does not
consume the Run runtime budget.

## Operation order

For `release=false`:

1. validate provider/deployment context and resolve the output path;
2. derive and record one complete resource plan;
3. look only for an idempotent resource already recorded for this run/ticket;
4. acquire one resource or lease using that plan;
5. durably register its handle and ownership immediately;
6. wait under finite deadlines and probe the exact assigned GPUs;
7. validate and atomically write `device_info.json` with the plan, then run
   `device_info_validation_command` after replacing only its path placeholder;
8. update bookkeeping to ready, post provenance, and emit `operation=provision`.

For `release=true`, skip acquisition and probing. Release the exact supplied
scope, verify the provider action, close bookkeeping, and emit
`operation=release` with no device artifact.

Use `customization.output_dir/device_info.json` when non-empty; otherwise use
`work_dir/device_info.json`. Write to a temporary sibling, flush, then
`os.replace`; reopen and validate before success.

## Device contract

A successful provision writes the exact top-level object defined by
`device_info_schema`. That supplied schema is the sole key/type authority; the
example below explains semantics but does not add aliases or defaults. The
cloud hardware, ids, prices, and timestamps are illustrative values only:

```json
{
  "schema_version": 1,
  "run_id": "<run id>",
  "ticket_id": "<ticket id>",
  "purpose": "inference",
  "provider": "cloud",
  "cloud_backend": "vastai",
  "instance_id": "12345",
  "auto_release": true,
  "host": "ssh.example",
  "ssh": {
    "host": "ssh.example",
    "port": 2222,
    "user": "root",
    "key_path": "/root/.ssh/id_ed25519",
    "password_path": ""
  },
  "gpu": {
    "has_gpu": true,
    "gpu_count": 1,
    "gpu_name": "NVIDIA RTX 4090",
    "vram_gb": 24,
    "vram_mb": 24564,
    "devices": [
      {"index": 0, "name": "NVIDIA RTX 4090", "vram_mb": 24564}
    ]
  },
  "cuda": {
    "driver_version": "550.54.15",
    "cuda_version": "12.4",
    "recommended_torch_index": "cu121"
  },
  "cost": {"dph_total": 0.42},
  "cluster": null,
  "instance": {
    "env_setup": "",
    "workdir": "/root/zevo/<run id>",
    "hf_cache": "/root/zevo/hf_cache",
    "visible_devices": "0"
  },
  "resource_plan": {
    "purpose": "inference",
    "required_working_set_gib": 40,
    "host_memory_components_gib": {
      "model_and_runtime": 24,
      "data_and_checkpoint": 16
    },
    "host_memory_formula_gib": 64,
    "site_min_ram_gib": 0,
    "num_gpus": 1,
    "min_vram_gb": 24,
    "min_ram_gb": 64,
    "min_cpus": 8,
    "time_limit_hours": 0,
    "cloud_backend": "vastai",
    "gpu_type": "",
    "docker_image": "nvidia/cuda:12.1.1-devel-ubuntu22.04",
    "disk_gb": 100,
    "slurm_partition": "",
    "slurm_account": "",
    "slurm_qos": "",
    "rationale": "Resolved from model, data profile, run horizon, and budget."
  },
  "probe_source": "remote_nvidia-smi",
  "probed_at": "2026-08-14T18:32:00Z"
}
```

For `cluster`, top-level `ssh` is the login node and `cluster` is the Slurm
submission route. It contains no allocation yet:

```json
{
  "cluster": {
    "jobid": "",
    "node": "",
    "requested_gpus": 1,
    "partition": "<actual partition>",
    "account": "",
    "qos": "",
    "container_image": "",
    "env_setup": "source ~/miniconda3/bin/activate zevo",
    "workdir": "/remote/root/<run-id>",
    "hf_cache": "/remote/root/hf_cache",
    "gpu_constraints": {
      "min_gpus_per_job": 1,
      "allocation_step": 1,
      "gpus_per_node": 8,
      "gpu_vram_gib": 80,
      "whole_node": false,
      "source": "live sinfo and QOS/account limits"
    }
  }
}
```

For cluster also set `instance_id=""`, `instance=null`, `gpu=null`, `cuda=null`,
`auto_release=false`, and `probe_source="ssh-environment"`. Preserve the typed
`container_image`; when it is empty, a matching site Skill may supply a verified
default to the later stage.

For `cloud` and `instance`, set `cluster=null` and add a direct route. On a
rented box use the login user's home: `workdir` is `<home>/zevo/<run-id>`,
`hf_cache` is `<home>/zevo/hf_cache` (`/root/...` for Vast.ai, `/home/ubuntu/...`
for Lambda and AWS), `env_setup` is empty (the pinned environment helper under
`~/zevo/env` is what later stages use), and `visible_devices` lists the probed
indices. Data, Inference, and Train read their remote directories from this
block, so a cloud device without it is unusable:

```json
{
  "instance": {
    "env_setup": "source ~/miniconda3/bin/activate zevo",
    "workdir": "/remote/root/<run-id>",
    "hf_cache": "/remote/root/hf_cache",
    "visible_devices": "0,1"
  }
}
```

Its `instance_id` is the stable SSH connection identity and `host` is the fixed
GPU host.

Never record secret values. Exactly one of `ssh.key_path` and
`ssh.password_path` is non-empty. Both are routing metadata; key/password
contents are not. For a password route, invoke SSH/SCP through
`sshpass -f <password_path>` without reading, printing, or copying the file.

## Probe and validation

Probe through the same route downstream will use:

- cloud: direct SSH;
- cluster: login-node SSH only, validating scheduler/storage/environment access;
- instance: direct SSH to the fixed GPU host, selecting only leased indices.

For cloud/instance, use a finite command deadline and query index, name, memory,
and driver version from `nvidia-smi`. For instance, `nvidia-smi` itself is not filtered by
`CUDA_VISIBLE_DEVICES`; pass the granted indices explicitly with `-i` so the
probe cannot report GPUs leased to another run.

The `CUDA Version` shown by `nvidia-smi` is the maximum CUDA level supported by
the installed driver, not proof of a locally installed toolkit or PyTorch
runtime. Record it as reported. `recommended_torch_index` is advisory only:
choose a wheel tag no newer than driver support when the mapping is known;
otherwise leave it empty. Downstream must still validate its actual environment.

For cloud/instance, the probe is also a health gate, and the gate is the
supplied helper, not a command you compose: after `wait_for_ssh` succeeds, run
`python3 <gpu_health_helper_path> --host <h> --port <p> --user <u> --key-path <k> --index <i>`
(one `--index` per assigned device) from `work_dir`. It queries every
`nvidia-smi` section separately, treats a section the driver does not support
as missing evidence rather than a defect (driver 570 names page retirement
`PAGE_RETIREMENT`, not `RETIRED_PAGES`, and a combined query exits 2), and
condemns a device only on an explicit pattern: `Remapping Failure Occurred :
Yes`, row-remapper `Pending : Yes` with uncorrectable remaps, a non-zero
uncorrected volatile ECC total, pending retired pages, or `Xid
48/63/64/79/94/95` in `dmesg`. Exit 0 is healthy, 1 is defective (its JSON
`defects` list is your evidence), 3 means the host was unreachable (retry
`wait_for_ssh`, do not condemn). Never infer a defect from a failed or empty
command, and do not hide a defective device behind a healthy sibling. On exit
1 for cloud: `destroy_instance` once, close bookkeeping, and fail with
`error_message` beginning `GPU hardware defect:` followed by the helper's
`defects`, backend, instance id and price; renting a replacement in the same
Ticket remains forbidden. For instance, fail the same way and name the index
so the operator can take the card out of the pool. Skip the gate for cluster,
whose allocation does not exist yet. Put the helper's JSON verdict in `notes`.
Include `failure_recovery` with scope `resource_plan`, the verdict as evidence,
and the requested allocation review; the error prefix alone does not select
the recovery route.

Success requires all of the following:

- SSH and, for cluster, scheduler-route validation succeeded;
- for cloud/instance, the health gate above passed on every assigned device;
- measured or cluster-requested device count equals `resource_plan.num_gpus`
  and does not exceed a positive Run `num_gpus` maximum;
- every assigned device meets `resource_plan.min_vram_gb`. That figure is the
  nameplate size providers print on the offer (decimal GB: "A10 (24 GB)",
  "A100 80GB"); the driver reports MiB, and a 24 GB card shows about 23028 MiB.
  A device meets the minimum when `vram_mb >= min_vram_gb × 953.67`
  (10^9 bytes per GB over 2^20 bytes per MiB), which is the engine's rule.
  Do not compare `vram_gb` (an integer-GiB floor) against the plan and do not
  destroy a rental because 23028 MiB looks smaller than 24;
- `instance` count and indices exactly equal the lease grant;
- SSH, job, workdir, ownership, backend, and cost fields are internally
  consistent; and
- the reopened file matches the final result.

Use the minimum assigned VRAM for top-level `vram_gb`. Preserve all devices in
`gpu.devices`; do not hide heterogeneous or undersized cards behind the first
row. A GPU ticket that probes no usable GPU is failure, not a successful CPU
contract.

## Cloud provider

For provision, select `cloud_backend` once from `available_cloud_backends`
(respecting a valid deployment preference), then keep it fixed through
acquisition and cleanup. A single-entry list is the Run's pin: if that backend
has no feasible offer or its launch fails for capacity, report the failure with
that evidence (name the backend, type, zone, and the provider's error). Keep
`acquire_state.json` at the work directory root. The engine recognizes confirmed
capacity rejection and schedules bounded backoff on this SAME Ticket; do not
request `replace_resource` when no instance exists or rent on another backend. Use only the shipped client:

```python
from zevo.providers.vastai import VastAIProvider
from zevo.providers.lambda_labs import LambdaCloudProvider
from zevo.providers.aws_ec2 import AwsEc2Provider
```

Do not call provider REST endpoints or boto3 directly. All three clients expose
`search_gpus`, `create_instance`, `list_instances`, `wait_for_ready`,
`get_ssh_details`, `wait_for_ssh`, and `destroy_instance`.

Before creating anything, query Zevo bookkeeping for an open resource belonging
to this same run/ticket. Reuse it only if the provider still reports it active
and the route probes successfully. An arbitrary active account instance belongs
to somebody else; do not reuse it. If the provider safety cap rejects a new
instance, fail with that evidence.

Search once with `resource_plan.num_gpus` and the remaining resolved resource plan. Vast.ai applies
host RAM/CPU filters and uses the supplied image/disk; Lambda offers fixed
instance types and ignores those fields; AWS offers EC2 instance types in the
configured region, already filtered to what the account's on-demand vCPU quota
can launch (`quota_vcpus` on each offer), and sizes the root disk from
`--disk-gb`. An empty AWS list usually means the quota for that GPU family is
below the smallest type's vCPU count; say so in the failure. Require a
non-empty offer list. Post a
cost-transparency message naming backend, offer/type, region when applicable,
GPU count/type/VRAM, and `dph_total` before creation.

Create and bring up the selected cheapest valid offer with the supplied
helper, not with code you write: from `work_dir`, run

```
python3 <cloud_acquire_helper_path> --backend <lambda|vastai|aws> --offer-id <id> \
  [--region <r>] [--docker-image <img> --disk-gb <n>] --ssh-key-path <key> \
  --name zevo-<run8> --run-id $RUN_ID --ticket-id $TICKET_ID --dph <dph_total> \
  --state acquire_state.json
```

It creates exactly one instance, POSTs the `provisioning` bookkeeping row
before any waiting (capturing the row `id`), waits for readiness *and* an IP,
reads the SSH route from the client's `ssh_host`/`ssh_port`/`ssh_user`, waits
for real SSH, probes `index,name,memory.total` and the driver/CUDA versions,
runs the GPU health gate on every index, and PATCHes the row to `ready` with
the measured hardware. On any failure after creation it destroys the
instance, verifies it at the provider, releases the row, and exits non-zero:
`1` provisioning failed (`error` says why), `2` defective GPU (`gpu_health`
carries the evidence; fail with `error_message` beginning `GPU hardware
defect:`), `4` the instance could not be created (nothing to clean up). Exit
`0` leaves `acquire_state.json` with `instance_id`, `row_id`, `ssh`, `probe`,
`gpu_health` and `remote_env`; build `device_info.json` from those fields plus
your resolved plan and run `device_info_validation_command`. `remote_env`
records that the helper uploaded `remote_env.sh` to `~/zevo/env/` and started
`build all` on the host in the background (pinned vLLM/torch and TRL
profiles); Inference and Train `ensure` their profile later. A
`remote_env.started=false` is not a provisioning failure: mention the reason
in `notes` and continue. Never rent a
replacement yourself. For confirmed capacity rejection, end the activation;
the engine owns the wait and retry. When reactivated, run the same helper with
the same plan, offer, region and market. Never delete an unresolved acquisition
journal: an unknown create outcome must be reconciled before another rental.

## Slurm site skills

Before any site command, inspect the installed Infrastructure Skills and load at
most one whose trigger matches `ssh_host` or the explicitly named site. The
site Skill may strengthen storage, partition, account, QOS, and probe rules; it
cannot change provider ownership or weaken this contract. If no Skill matches,
use the generic procedure below. If more than one could match, fail visibly.

## Cluster provider

Use the typed `ssh_*`, `slurm_*`, `env_setup`, and `remote_dir`; do not reread a
different provider's environment values. Require a non-empty absolute
`remote_dir`. Resolve the remote user's canonical `$HOME` and fail if the root
is HOME or one of its descendants. Never synthesize or substitute a storage
root. Use `<remote-root>/<run_id>` or, for standalone work,
`<remote-root>/standalone/<ticket_id>` as `cluster.workdir`; keep
the shared cache outside it. The default HF cache is
`<remote-root>/hf_cache`; a matched site Skill may override that location.

Copy the configured authentication route into `device_info.ssh` exactly:
`ssh_key_path` becomes `key_path` and `ssh_password_path` becomes
`password_path`. Exactly one is non-empty. Use that same method for every
login-node command and never fall back to another mounted credential.

Inspect the configured partition and account/QOS eligibility with read-only
Slurm commands. Live scheduler output is authoritative. Verify that `sbatch`,
`squeue`, `sacct`, the configured environment activation, and writable remote
Run/cache directories are available without submitting any job. A login-node
environment check may import lightweight dependencies, but it must not load a
model or claim compute-node GPU/CUDA facts.

Resolve a conservative route plan for the downstream stage. Record the
partition/account/QOS, CPU, RAM, GPU type, planning GPU count, and walltime.
The cluster GPU count is a schema-required estimate, not a held allocation or
a minimum for Train. Each stage independently chooses a legal GPU count from
its workload and the discovered constraints before submission.
If a requested GPU mapping or account
association cannot be established from live read-only state, fail visibly.
Also record `cluster.gpu_constraints` from that same evidence: the minimum GPUs
per job, legal cluster-wide allocation increment, maximum GPUs per node,
approximate VRAM per GPU (zero only when genuinely unknown), whether partial
nodes are forbidden, and a short evidence label. These are reusable scheduler
capabilities, not the Train allocation. Downstream engine planning uses them to
round every Data/Inference/Train request independently against fresh node and
QoS headroom. For example, a site
that allows partial eight-GPU nodes records `1/1/8/false`; a whole four-GPU
node site records `4/4/4/true`. Never copy the current Train GPU count into
these capability fields unless the live scheduler really imposes it.

Write cluster `device_info.json` as an access contract:

- `provider="cluster"`, empty `instance_id`, and `auto_release=false`;
- `ssh` copied exactly from the typed route;
- `cluster.jobid=""` and `cluster.node=""`, with resolved scheduler hints,
  `requested_gpus=resource_plan.num_gpus` (the route planning estimate),
  `cluster.nodes=resource_plan.nodes`, configured container image,
  environment setup, Run workdir, and shared HF cache. The planning estimate
  must be an exact multiple of `cluster.nodes`. A downstream stage renders its
  own `#SBATCH` GPU and node directives from the engine-owned `slurm_job`
  contract, which may use a different count;
- `gpu=null`, `cuda=null`, `probe_source="ssh-environment"`, and zero cost.

Never call `sbatch`, `salloc`, or `srun` in cluster provision. The consuming
Train or Inference ticket writes `train.sbatch` or `predict.sbatch`, submits and
registers that exact job, then ends its activation. The deterministic backend
Scheduler owns low-frequency monitoring, queue-deadline enforcement,
cancellation, terminal bookkeeping, and the wake that lets the same Ticket
collect results.

## Instance provider

This mode uses one fixed GPU server reachable directly through the typed SSH
connection. It requires a non-empty `run_id`; it has no Slurm allocation,
partition, QOS, queue, walltime, or JOBID.

Reuse the Run's device lease across Train/Inference stages while the host and
exact indices still probe healthy. Query physical index, UUID, GPU utilization,
used/total memory, and active compute processes directly over SSH. An index is
idle only when GPU utilization is zero, no compute process owns it, and memory
use is no more than the node's driver-only baseline. Unknown or stale probe
state is not idle; unknown VRAM cannot satisfy a hard minimum.

Build exactly one body from `gpu_lease_request_schema`: `run_id`, `ticket_id`,
`num_gpus=resource_plan.num_gpus`, `min_vram_gb`, and one `allocations` entry.
That candidate uses `jobid=<stable SSH connection identity>`, `node=<SSH host>`,
and the measured `gpu_count`, `idle_gpu_indices`, `gpu_name`, and `vram_gb`.
The legacy key name `jobid` is only the lease-ledger host key here; it is not a
Slurm id. Validate locally and POST once. Never discover a mutation schema by
sending guessed bodies.

Use the returned indices and `visible_devices` exactly. Immediately re-probe
only those physical indices over direct SSH to close the race between probe and
lease creation. If one became busy, delete this Run's lease, exclude that slice,
refresh once, and retry with a changed candidate set. A final 409 or exhausted
bounded re-probe is failure; never run on a busy card.

Write `provider="instance"`, the stable SSH connection identity as
`instance_id`, `auto_release=false`, `cluster=null`, and the non-empty
`instance.visible_devices`. Do not register an `InfraInstance` lifecycle row:
the machine was neither created nor scheduled by Zevo. The GPU lease ledger is
the arbitration and usage record.

## Release operation

Require a provider and exact `instance_id`. Return success only after the
release action is verified:

- `cloud`: require `cloud_backend`, invoke
  `destroy_instance(instance_id)` on that backend, and verify termination.
- `cluster`: no Infrastructure release ticket is valid because provision holds
  no job. Stage cancellation and final cleanup use the exact Train/Inference
  bookkeeping JOBID.
- `instance`: terminate only processes carrying this Run's exact
  `ZEVO_TICKET_ID` values, then DELETE `/api/gpu/leases?run_id=<run_id>` and
  verify no live lease remains. Never reboot or stop the host.

Release is idempotent: a provider-confirmed absent cloud instance or an
already-returned instance lease is success with an
“already released” note. A failed destroy call alone is not proof of absence;
query provider state before making that claim.

After the provider action, mark matching open Infrastructure bookkeeping rows
released with a reason. Remove only the run-scoped remote workdir after proving
the path contains the exact run id and is below the configured remote root;
never delete the shared HF cache.

A release result has `operation="release"`, the requested provider and handle,
`auto_release=false`, empty `device_info_path`, and a specific note. Failure
preserves any discovered target handle and backend; it does not invent device
measurements.

## Final output

The final stdout line is exactly one `InfraResult`:

| Field | Rule |
|---|---|
| `status`, `ticket_id`, `operation` | Echo the id and exact `provision` or `release` operation. |
| `device_info_path` | Valid absolute local artifact only after successful provision; empty otherwise. |
| `provider`, `instance_id`, `cloud_backend`, `auto_release` | Empty/false on usable provision because `device_info.json` owns those facts. On release or failure, report only lifecycle identity needed for cleanup/audit and preserve acquired handles. |
| `error_message`, `notes` | Empty error on success; otherwise specific failure plus acquisition/probe provenance. |

On failure, use `status="failed"`, an empty artifact path, and a specific error.
Preserve any acquired `instance_id` and `cloud_backend`. `degraded` is valid only
for an explicitly accepted non-strict shortfall and otherwise follows provision
success invariants; the exact deviation belongs in `notes` and the artifact.

## Phases

Emit only phases that occur:

```text
__PHASE__:<ticket_id>:resolving_resource@<unix-time>
__PHASE__:<ticket_id>:acquiring_resource@<unix-time>
__PHASE__:<ticket_id>:waiting_ready@<unix-time>
__PHASE__:<ticket_id>:probing_gpu@<unix-time>
__PHASE__:<ticket_id>:writing_output@<unix-time>
__PHASE__:<ticket_id>:releasing_resource@<unix-time>
```

Post `Starting:` and `Done:` provenance as required by the shared contract. For
cloud, add the pre-create cost message. Print nothing after the final JSON.

Slurm allocation lifetime and topology are independent: `per_run` supports
single-node and multi-node resource plans. Infrastructure publishes the total
GPU count and equal per-node count. The backend acquires that envelope with the
first workload. Each stage must render its own `slurm_job` topology, not copy
the allocation's total into a single-node launcher. Train can span the nodes;
current Data, Inference, Evaluation and Registry executors use one node of the
retained envelope. Do not claim distributed inference support from a multi-node
allocation alone. All nodes must share durable artifact paths and compatible
runtime/container access. The backend serializes workloads and verifies cleanup
across the allocation before reusing it.


## Whole-run allocation duration

For `per_run`, use the engine-owned
`run_context.iteration_horizon.continuous_optimization` flag. It is true for
full/customized/auto optimization with no iteration limit, and false for a
single-stage task or a bounded iteration budget. Do not invent a two-iteration
horizon for an unlimited Run.

- Continuous optimization: request the effective maximum duration of the
  **selected** partition/QoS/account, capped by the user's remaining runtime
  budget when present. Do not switch QoS to obtain a longer maximum.
- Finite work: set `estimated_run_hours` for the known remaining work, including
  Data, model loading, evaluation and the bounded training iterations. Add
  `runtime_buffer_hours` for uncertainty (normally 25%, with rationale).
  Cap the sum by the platform limit and the user's remaining runtime budget.

Probe scheduler limits and record their smallest applicable value in
`platform_max_runtime_hours`, with commands/results in
`platform_runtime_limit_evidence`. A continuous Run requires a verified finite
limit; missing/unknown limits must be discovered, not replaced with an invented
maximum or a guessed two-round estimate. If the site has no finite maximum,
obtain an explicit finite allocation policy instead of requesting infinity.
Never assume a universal 14 days. For finite work only, legacy artifacts without
an estimate retain their `time_limit_hours` request subject to current caps.

The backend chooses this policy from the Run at each new per-run Slurm
allocation and records the policy, cap evidence and requested minutes in
allocation metadata. It computes the remaining user budget at submission,
excluding queue wait according to the normal Run budget rules; zero remaining
time under a positive user limit means exhausted, not unlimited. Round down at
caps so a request never exceeds the permitted duration.

`time_limit_hours` remains the compatible stage/provider request field; derive
it from the same policy. An existing allocation's deadline does not change.
Release early when work finishes; use verified saved progress and a new
allocation when work remains at expiry. Per-stage submissions still use their
finite stage plan.

### Optional Slurm reservation

Read the selected SSH connection's SKILL.md before writing cluster routing.
If it requires a reservation, query `scontrol show reservation <name> -o`,
verify its validity window, permitted Users/Accounts/Groups and partition/node
scope against the current identity, and record the exact name in
`device_info.json` under `cluster.reservation`. A busy reservation is a queue
wait, not permission to switch to unreserved nodes. Report missing, expired or
unauthorized reservations instead of silently omitting them. If the skill does
not specify a reservation, leave `cluster.reservation` empty (the default).
The Engine scopes capacity probes and all new allocation controllers to this
field; repairs and continuations must preserve it. This is separate from the
resource plan and does not require a new Infra ticket for each submission.
