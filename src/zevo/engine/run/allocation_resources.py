"""Keep retained allocation capacity separate from a workload's topology.

Legacy rows describe both with gpu_count/meta.nodes. New rows keep those fields
as execution evidence and store the allocation envelope separately in metadata.
"""
from dataclasses import dataclass, asdict, replace


@dataclass(frozen=True)
class GpuShape:
    num_gpus: int
    nodes: int = 1

    def __post_init__(self):
        if self.num_gpus < 1 or self.nodes < 1 or self.num_gpus % self.nodes:
            raise ValueError("GPU topology requires positive, equal GPUs per node")

    @property
    def gpus_per_node(self):
        return self.num_gpus // self.nodes

    def contains(self, other):
        return self.nodes >= other.nodes and self.gpus_per_node >= other.gpus_per_node

    def metadata(self):
        return {**asdict(self), "gpus_per_node": self.gpus_per_node}


def retained_shape(row):
    stored = (row.meta or {}).get("allocation_resources")
    if stored is not None:
        return GpuShape(int(stored["num_gpus"]), int(stored["nodes"]))
    return GpuShape(int(row.gpu_count), int((row.meta or {}).get("nodes") or 1))


def planned_allocation(contract, info, mode):
    workload = GpuShape(contract.num_gpus, contract.nodes)
    if mode != "per_run" or getattr(contract, "resource_plan_source", "") == "user instruction":
        return workload
    plan = getattr(info, "resource_plan", None)
    envelope = GpuShape(int(getattr(plan, "num_gpus", workload.num_gpus)),
                        int(getattr(plan, "nodes", workload.nodes)))
    if not envelope.contains(workload):
        raise ValueError("workload exceeds the Infrastructure allocation plan; publish a revised resource plan")
    return envelope


def retained_workload_selection(selection, info, *, stage, maximum_gpus=0,
                                requested_gpus=0, registered=False,
                                inference_gpus_per_replica=0, train_world_size_pin=0):
    # Never rewrite already-submitted execution evidence, including old rows.
    if registered or requested_gpus:
        return selection
    plan = GpuShape(info.resource_plan.num_gpus, info.resource_plan.nodes)
    if maximum_gpus and plan.num_gpus > maximum_gpus:
        raise ValueError("run allocation exceeds the Run GPU maximum")
    # Existing single-node runs keep their previous GPU count. Single-node
    # executors can also use one node of a distributed retained allocation.
    nodes = plan.nodes if stage == "train" else 1
    gpus = nodes * plan.gpus_per_node
    if stage == "train" and train_world_size_pin and train_world_size_pin != gpus:
        if not plan.contains(GpuShape(selection.num_gpus, selection.nodes)):
            raise ValueError("pinned Train topology exceeds the allocation plan; replan Infrastructure")
        return selection
    if stage == "inference" and inference_gpus_per_replica:
        if gpus < inference_gpus_per_replica or gpus % inference_gpus_per_replica:
            raise ValueError("inference replica does not fit one retained node; replan the inference execution")
    return replace(selection, num_gpus=gpus, nodes=nodes,
                   gpus_per_node=plan.gpus_per_node, source="run allocation",
                   rationale="use the workload's node subset of the retained resource plan")
