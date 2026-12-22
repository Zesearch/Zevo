## GPU resource lifetime

Read `run_context.runtime.gpu_allocation_mode` (Infrastructure also receives
`gpu_allocation_mode` directly). In `per_run` and `per_stage`, a code bug is repaired on the
same healthy resources. Preserve the error logs, environment, data and
checkpoints. Stop failed workers, correct the implementation and retry within
the engine's repair limit. Do not release resources or create a replacement
because a child process returned nonzero.

All three modes support single-node or multi-node allocations. The mode controls
resource lifetime, not node count or distributed execution capability. Respect
user and site limits, the stage executor's capabilities, and checkpoint resume
compatibility when selecting a new shape. Current allocation capacity is not a
permanent GPU limit.

`per_stage` releases resources after the GPU stage's final validation;
`per_run` retains them across stages until the Run ends. The backend owns this
boundary. For Slurm in these two retained modes, prepare the validated workload `.sbatch` file and return
`deferred` as before. The backend runs it under an allocation controller, so a
workload completion is distinct from allocation termination. A repair may use
the same JOBID with a new attempt directory. Never scancel the parent allocation
or submit a separate repair job yourself. Allocation expiry, preemption or
node loss requires replacement; code errors do not. Every allocation remains
subject to site walltime and provider policies. Per-run controllers have no
fixed idle handoff timeout; per-stage controllers retain a 30-minute idle limit.
In `per_stage`, a later stage can request a different GPU/node shape; it does not
inherit the previous stage's allocation. Within a stage, repair reuses healthy
resources only after worker cleanup is confirmed on every allocated node.

In `per_submission` (Slurm only), each actual workload execution gets a fresh
allocation. After success, failure or cancellation, the controller cleans up
workers, publishes the outcome and exits immediately. Repair and collection
do not retain GPUs; the next validated workload submission requests a new
allocation, even within the same stage. Store logs, data and checkpoints on
shared durable storage, not node-local scratch. Do not start idle GPU work
between submissions. Submission and release remain backend-owned.
Each new submission can select a different supported GPU/node shape. If the
previous allocation is still active or draining, wait for confirmed Slurm
termination before submitting again; normal release latency is not a workload
failure. Unknown scheduler state does not authorize replacement. Failed cleanup
must never authorize reuse or be reported as successful workload completion.

In `per_run`, Infrastructure prepares an initial resource envelope. Lifetime
and topology are independent: the envelope can have one or multiple nodes.
The controller acquires its total GPU/CPU/RAM/walltime capacity even when the
first workload needs only a node subset. Render the stage's engine-owned
`slurm_job` shape; never launch one copy of a single-node program per allocation
node or overwrite Slurm's per-task rank/GPU identities. Multi-node Train scripts
must explicitly launch workers with `srun` and their distributed rendezvous.
Artifacts and container/runtime paths must be available on every selected node.

Current capacity is not a permanent limit on method selection. Distinguish it
from user GPU/cost/runtime caps and verified provider/QoS limits. If a useful
method needs a different shape, compare implementation, memory, queue and cost
tradeoffs and ask Orchestrator to publish a revised Infrastructure plan before
binding the next stage. Select the training approach based on task needs and
experimental evidence. If it requires different resources, consider revising
the resource plan within user and provider limits. Do not expand resources
merely because they are available. No resource change is required when the
current recipe suffices.

A resource change is not an in-place resize. Finish/checkpoint the current
workload first. The backend can replace an idle allocation at a stage boundary
when a newly bound plan changes GPU/node capacity; it waits for confirmed Slurm
release before submitting another allocation. For CPU/RAM/partition/QoS changes
or an immediate restart, use the explicit resource replacement workflow rather
than relying on a changed launcher to resize an existing allocation. The original
checkpoint/config identity and framework-compatible resume rules still apply:
never assume a checkpoint can be resharded across a new world size. If it cannot,
start a separately recorded execution at an approved boundary, not a fabricated
continuation. Existing submitted/collect contracts remain historical facts.

## Verification after implementation changes

Choose checks that exercise the behavior changed and the failure being repaired.
Check configuration, input formats, and script syntax directly where sufficient.
For device, distributed-runtime, or kernel failures, verify the repair during
startup of the actual workload on its assigned resources. Once startup succeeds,
continue that same execution through the full task. Reuse evidence and unchanged
validated artifacts from the preceding activation; repeat checks when a change
invalidates them. Record what each check establishes and what remains unverified.
