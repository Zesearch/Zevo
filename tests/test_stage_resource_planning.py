"""Coarse stage sizing stays dynamic while honoring each cluster's rules."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from zevo.contracts.infrastructure import (
    InfrastructureDeviceInfo,
    InfrastructureResourcePlan,
)
from zevo.engine.run.resource_planning import (
    SlurmCapacitySnapshot,
    model_parameter_billions,
    plan_stage_resources,
)
from zevo.engine.run.slurm_capacity import parse_slurm_capacity
from zevo.engine.run import runner


def _cluster_info(
    *,
    plan_gpus: int = 8,
    plan_nodes: int = 1,
    constraints: dict | None = None,
) -> InfrastructureDeviceInfo:
    plan = InfrastructureResourcePlan(
        purpose="train",
        required_working_set_gib=40,
        host_memory_components_gib={"model_and_runtime": 40},
        host_memory_formula_gib=64,
        site_min_ram_gib=0,
        num_gpus=plan_gpus,
        nodes=plan_nodes,
        min_vram_gb=40,
        min_ram_gb=64,
        min_cpus=8,
        time_limit_hours=8,
        disk_gb=0,
        rationale="rough Train envelope with safety room",
    )
    return InfrastructureDeviceInfo(
        run_id="run-1",
        ticket_id="infra-run-1",
        purpose="train",
        provider="cluster",
        auto_release=False,
        host="login.example",
        ssh={
            "host": "login.example", "port": 22, "user": "user",
            "key_path": "/key",
        },
        cluster={
            "requested_gpus": plan_gpus,
            "nodes": plan_nodes,
            "workdir": "/project/zevo/run-1",
            "hf_cache": "/project/zevo/cache/hf",
            "gpu_constraints": constraints,
        },
        cost={"dph_total": 0},
        resource_plan=plan,
        probe_source="ssh-environment",
        probed_at="2026-09-14T12:00:00Z",
    )


def _beta_constraints() -> dict:
    return {
        "min_gpus_per_job": 4,
        "allocation_step": 4,
        "gpus_per_node": 4,
        "gpu_vram_gib": 189,
        "whole_node": True,
        "source": "live beta QOS MinTRES and sinfo",
    }


def test_model_size_hint_is_read_without_a_network_lookup() -> None:
    assert model_parameter_billions("allenai/Olmo-3.1-32B-Instruct-SFT") == 32
    assert model_parameter_billions("org/model-without-size") is None


def test_beta_rounds_small_inference_estimate_to_its_four_gpu_minimum() -> None:
    info = _cluster_info(
        plan_gpus=8, plan_nodes=2, constraints=_beta_constraints(),
    )
    selected = plan_stage_resources(
        stage="inference",
        base_model="allenai/Olmo-3.1-32B-Instruct-SFT",
        info=info,
        maximum_gpus=8,
    )
    assert selected.estimated_gpus == 1
    assert (selected.num_gpus, selected.nodes, selected.gpus_per_node) == (4, 1, 4)
    assert "tier 4" in selected.rationale


def test_same_model_uses_two_gpu_tier_on_a_partial_eighty_gib_node() -> None:
    info = _cluster_info(constraints={
        "min_gpus_per_job": 1,
        "allocation_step": 1,
        "gpus_per_node": 8,
        "gpu_vram_gib": 80,
        "whole_node": False,
        "source": "live generic partition",
    })
    selected = plan_stage_resources(
        stage="inference",
        base_model="allenai/Olmo-3.1-32B-Instruct-SFT",
        info=info,
        maximum_gpus=8,
    )
    assert (selected.estimated_gpus, selected.num_gpus, selected.nodes) == (2, 2, 1)


def test_train_estimates_its_own_gpu_count_and_data_starts_small() -> None:
    info = _cluster_info(
        plan_gpus=8, plan_nodes=2, constraints=_beta_constraints(),
    )
    train = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, maximum_gpus=8,
    )
    data = plan_stage_resources(
        stage="data", base_model="org/32B", info=info, maximum_gpus=8,
    )
    assert (train.estimated_gpus, train.num_gpus, train.nodes) == (4, 4, 1)
    assert "full-parameter Adam/FSDP" in train.rationale
    assert (data.estimated_gpus, data.num_gpus, data.nodes) == (1, 4, 1)


def test_beta_minimum_never_silently_exceeds_a_run_cap() -> None:
    info = _cluster_info(
        plan_gpus=8, plan_nodes=2, constraints=_beta_constraints(),
    )
    with pytest.raises(ValueError, match="no valid inference GPU tier"):
        plan_stage_resources(
            stage="inference", base_model="org/7B", info=info, maximum_gpus=2,
        )


def test_collect_preserves_the_registered_job_shape() -> None:
    info = _cluster_info(plan_nodes=2, constraints={
        "min_gpus_per_job": 1,
        "allocation_step": 1,
        "gpus_per_node": 4,
        "whole_node": False,
        "source": "live scheduler",
    })
    selected = plan_stage_resources(
        stage="train",
        base_model="org/model",
        info=info,
        maximum_gpus=8,
        registered_gpus=6,
        registered_nodes=2,
        live_capacity=SlurmCapacitySnapshot((0, 0), 0),
    )
    assert (selected.num_gpus, selected.nodes, selected.gpus_per_node) == (6, 2, 3)
    assert selected.source == "registered scheduler job"


def test_missing_cluster_constraints_are_not_silently_guessed() -> None:
    with pytest.raises(ValueError, match="gpu_constraints"):
        _cluster_info(plan_gpus=8, plan_nodes=2, constraints=None)


def _partial_node_constraints() -> dict:
    return {
        "min_gpus_per_job": 1,
        "allocation_step": 1,
        "gpus_per_node": 8,
        "gpu_vram_gib": 180,
        "whole_node": False,
        "source": "sinfo and QoS limits",
    }


def test_train_uses_smallest_safe_tier_even_when_more_gpus_are_idle() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    full = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, live_capacity=SlurmCapacitySnapshot((4, 4), 8),
    )
    assert (full.num_gpus, full.nodes, full.gpus_per_node) == (4, 1, 4)
    assert full.source == "live Slurm capacity"

    reduced = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, live_capacity=SlurmCapacitySnapshot((4, 4), 6),
    )
    assert (reduced.num_gpus, reduced.nodes, reduced.gpus_per_node) == (4, 1, 4)

    queued = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, live_capacity=SlurmCapacitySnapshot((2, 2), 2),
    )
    assert queued.num_gpus == 4
    assert "wait in Slurm" in queued.rationale


def test_full_train_needs_more_gpus_when_each_gpu_has_less_vram() -> None:
    constraints = {**_partial_node_constraints(), "gpu_vram_gib": 80}
    info = _cluster_info(plan_gpus=4, constraints=constraints)
    selected = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info,
    )
    assert (selected.estimated_gpus, selected.num_gpus) == (8, 8)
    bounded = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, maximum_gpus=4,
    )
    assert bounded.num_gpus == 4
    assert bounded.estimated_gpus == 8
    assert "concrete memory preflight" in bounded.rationale


def test_lora_and_inference_do_not_take_extra_gpus_merely_because_they_are_free() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    capacity = SlurmCapacitySnapshot((8, 8), 16)
    lora = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        train_use_peft=True, info=info, live_capacity=capacity,
    )
    inference = plan_stage_resources(
        stage="inference", base_model="org/32B",
        info=info, live_capacity=capacity,
    )
    assert lora.num_gpus == 1
    assert inference.num_gpus == 1


def test_large_inference_suite_scales_to_independent_replicas() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="inference", base_model="org/32B", info=info,
        inference_members=17, inference_rows=30_000,
        live_capacity=SlurmCapacitySnapshot((4, 4), 8), maximum_gpus=8,
    )
    assert (selected.estimated_gpus, selected.num_gpus, selected.nodes) == (1, 4, 1)
    assert "4 model replica(s)" in selected.rationale


def test_inference_parallelism_respects_model_group_size_and_live_capacity() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="inference", base_model="org/32B", info=info,
        inference_members=17, inference_rows=30_000,
        inference_gpus_per_replica=2,
        live_capacity=SlurmCapacitySnapshot((4, 4), 6), maximum_gpus=8,
    )
    assert (selected.estimated_gpus, selected.num_gpus) == (2, 4)
    assert "2 model replica(s)" in selected.rationale

    queued = plan_stage_resources(
        stage="inference", base_model="org/32B", info=info,
        inference_members=17, inference_rows=30_000,
        inference_gpus_per_replica=2,
        live_capacity=SlurmCapacitySnapshot((1, 1), 2), maximum_gpus=8,
    )
    assert queued.num_gpus == 2


def test_small_inference_uses_one_model_group_even_with_idle_gpus() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="inference", base_model="org/32B", info=info,
        inference_members=1, inference_rows=50,
        live_capacity=SlurmCapacitySnapshot((8,), 8), maximum_gpus=8,
    )
    assert selected.num_gpus == 1


def test_probe_failure_keeps_minimum_safe_shape() -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, capacity_error="Slurm capacity probe timed out",
    )
    assert selected.num_gpus == 4
    assert "timed out" in selected.rationale


def test_train_uses_infra_fallback_when_model_size_is_unknown() -> None:
    info = _cluster_info(plan_gpus=8, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="train", base_model="org/model-without-size",
        training_method="sft", info=info,
    )
    assert selected.num_gpus == 8
    assert "conservative fallback" in selected.rationale


def test_train_uses_infra_fallback_when_method_is_not_selected() -> None:
    info = _cluster_info(plan_gpus=8, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="train", base_model="org/32B", info=info,
    )
    assert selected.num_gpus == 8
    assert "conservative fallback" in selected.rationale


def test_pinned_train_world_size_is_exact_and_must_fit() -> None:
    info = _cluster_info(plan_gpus=8, constraints=_partial_node_constraints())
    selected = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, train_world_size_pin=6, maximum_gpus=8,
    )
    assert (selected.estimated_gpus, selected.num_gpus, selected.nodes) == (4, 6, 1)
    assert selected.source == "pinned Train world_size"
    smaller = plan_stage_resources(
        stage="train", base_model="org/32B", training_method="sft",
        info=info, train_world_size_pin=2,
    )
    assert smaller.num_gpus == 2
    with pytest.raises(ValueError, match="no valid train GPU tier"):
        plan_stage_resources(stage="train", base_model="org/32B", training_method="sft",
                             info=info, train_world_size_pin=6, maximum_gpus=4)


def test_slurm_snapshot_parses_node_and_qos_headroom() -> None:
    raw = (
        "node-a |gpu:b200:8(S:0-1)|gpu:b200:4(IDX:0-3)|mix-\n"
        "node-b |gpu:b200:8(S:0-1)|gpu:b200:4(IDX:0-3)|mix-\n"
        "cpu-only|(null)|(null)|idle\n"
        "node-c |gpu:b200:8(S:0-1)|gpu:b200:0|drain\n"
        "__ZEVO_QOS_LIMIT__\n"
        "research|cpu=180,gres/gpu=10,mem=1440000M\n"
        "__ZEVO_RUNNING_QOS_JOBS__\n"
        "research cpu=16,mem=100G,node=1,gres/gpu=2,gres/gpu:b200=2\n"
        "research cpu=8,mem=64G,node=1,gres/gpu=2,gres/gpu:b200=2\n"
    )
    snapshot = parse_slurm_capacity(raw, qos="research")
    assert snapshot.free_gpus_by_node == (4, 4)
    assert snapshot.qos_free_gpus == 6
    assert snapshot.immediately_free_gpus == 6


def test_incomplete_qos_snapshot_fails_closed_to_static_planning() -> None:
    raw = "node-a|gpu:8|gpu:0|idle\n"
    with pytest.raises(ValueError, match="QoS limits"):
        parse_slurm_capacity(raw, qos="research")


@pytest.mark.parametrize("stage", ["data", "train", "inference", "evaluation", "registry"])
def test_per_run_multinode_plan_keeps_stage_and_allocation_separate(tmp_path, monkeypatch, stage):
    info = _cluster_info(plan_gpus=8, plan_nodes=2, constraints=_beta_constraints())
    path = tmp_path / "device_info.json"
    path.write_text(info.model_dump_json())
    run = SimpleNamespace(gpu_provider="cluster", gpu_allocation_mode="per_run",
                          num_gpus=0, max_queue_wait_hours=24)
    ticket = SimpleNamespace(id="stage-1", run_id="run-1", status="queued", lane="optimization",
                             payload={"base_model": "org/32B"})
    existing = None
    async def latest(*args):
        return existing
    async def probe(*args):
        return SlurmCapacitySnapshot((4, 4), 8)
    monkeypatch.setattr(runner, "_latest_slurm_resource_request", latest)
    monkeypatch.setattr(runner, "probe_slurm_capacity", probe)
    monkeypatch.setattr(runner, "_validation_sets", lambda run: [])
    async def build():
        return await runner._slurm_stage_job_contract(run=run, ticket=ticket,
            work_dir=str(tmp_path), filename="work.sbatch", device_info_path=str(path),
            session=None, stage=stage)
    contract = asyncio.run(build())
    assert (contract.num_gpus, contract.nodes) == ((8, 2) if stage == "train" else (4, 1))
    # A refreshed Infrastructure plan never changes a collect contract.
    existing = SimpleNamespace(id="registered", gpu_count=4, instance_id="123", meta={
        "nodes": 1, "scheduler_state": "RUNNING", "status_path": contract.status_path,
        "remote_script": contract.remote_script_path, "remote_workdir": contract.remote_work_dir,
    })
    collected = asyncio.run(build())
    assert collected.phase == "collect"
    assert (collected.num_gpus, collected.nodes) == (4, 1)


def test_stage_contract_probes_only_before_new_submission(tmp_path, monkeypatch) -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    path = tmp_path / "device_info.json"
    path.write_text(info.model_dump_json(), encoding="utf-8")
    run = SimpleNamespace(gpu_provider="cluster", num_gpus=8, max_queue_wait_hours=24)
    ticket = SimpleNamespace(
        id="train-run-001", run_id="run-1",
        status="queued",
        payload={"base_model": "org/32B", "training_method_pin": "sft"},
    )
    observed = []
    job_row = None

    async def latest(*_args):
        return job_row

    async def probe(_info):
        observed.append("probe")
        return SlurmCapacitySnapshot((4, 4), 8)

    monkeypatch.setattr(runner, "_latest_slurm_resource_request", latest)
    monkeypatch.setattr(runner, "probe_slurm_capacity", probe)

    async def contract(stage="train"):
        return await runner._slurm_stage_job_contract(
            run=run, ticket=ticket, work_dir=str(tmp_path), filename="train.sbatch",
            device_info_path=str(path), session=None, stage=stage,
        )

    submit = asyncio.run(contract())
    assert submit.phase == "submit"
    assert (submit.num_gpus, submit.nodes) == (4, 1)
    assert observed == ["probe"]
    script = tmp_path / "train.sbatch"
    script.write_text("\n".join((
        "#!/bin/bash",
        f"#SBATCH --job-name={submit.job_name}",
        f"#SBATCH --gpus={submit.num_gpus}",
        f"#SBATCH --output={submit.stdout_path}",
        f"#SBATCH --error={submit.stderr_path}",
        submit.runtime_prologue,
        submit.lifecycle_prologue,
        "python train.py",
    )), encoding="utf-8")
    (tmp_path / "train.py").write_text(
        "from zevo_train_checkpoint import commit_checkpoint_directory\n"
        "if __name__ == '__main__':\n"
        "    commit_checkpoint_directory('/tmp/staging', '/tmp/final')\n",
        encoding="utf-8",
    )
    config_path = tmp_path / "train_config.yaml"
    config_path.write_text("test stub", encoding="utf-8")
    training = SimpleNamespace(
        world_size=8, distributed=SimpleNamespace(nodes=1, gpus_per_node=8),
        adaptive_evaluation=False,
    )
    monkeypatch.setattr(
        runner, "load_train_config", lambda _path: SimpleNamespace(training=training),
    )
    monkeypatch.setattr(runner, "validate_cluster_train_config", lambda _cfg: None)
    problem = runner._slurm_stage_result_problem(
        SimpleNamespace(slurm_job=submit), str(script), "train.py",
        configuration_path=str(config_path),
    )
    assert "world_size differs" in problem
    training.world_size = 4
    training.distributed.gpus_per_node = 4
    assert runner._slurm_stage_result_problem(
        SimpleNamespace(slurm_job=submit), str(script), "train.py",
        configuration_path=str(config_path),
    ) == ""

    # New SFT work orders require response checks; historical inputs above do not.
    monkeypatch.setattr(
        runner, "load_train_config",
        lambda _path: SimpleNamespace(training=training, training_method="sft"),
    )
    guarded = SimpleNamespace(slurm_job=submit, response_helper_path="helper.py")
    assert "validate actual constructed responses" in runner._slurm_stage_result_problem(
        guarded, str(script), "train.py", configuration_path=str(config_path),
    )
    with (tmp_path / "train.py").open("a") as program:
        program.write(
            "from zevo_training_response import validate_training_response\n"
            "validate_training_response('A', expected_response='A', input_ids=[1], labels=[1])\n"
        )
    assert runner._slurm_stage_result_problem(
        guarded, str(script), "train.py", configuration_path=str(config_path),
    ) == ""

    job_row = SimpleNamespace(
        id="request-1", gpu_count=6, instance_id="12345", status="RUNNING",
        meta={"nodes": 2, "gpus_per_node": 3},
    )
    collect = asyncio.run(contract())
    assert collect.phase == "collect"
    assert (collect.num_gpus, collect.nodes) == (6, 2)
    assert observed == ["probe"]

    ticket.status = "repairing"
    job_row.status = "released"
    job_row.meta = {
        "nodes": 2,
        "gpus_per_node": 3,
        "scheduler_state": "FAILED",
        "execution_attempt": 1,
        "status_path": submit.status_path,
        "remote_workdir": submit.remote_work_dir,
        "remote_script": submit.remote_script_path,
    }
    retry = asyncio.run(contract())
    assert retry.phase == "submit"
    from zevo.contracts.infrastructure import SlurmStageJobContract
    previous = SlurmStageJobContract.model_validate(retry.previous_execution)
    assert previous.phase == "collect"
    assert previous.job_id == "12345"
    assert previous.status_path == submit.status_path
    assert previous.stdout_path.replace("%j", previous.job_id).endswith("slurm-12345.out")
    assert retry.attempt == 2
    assert retry.retry_of_bookkeeping_row_id == "request-1"
    assert retry.retry_of_job_id == "12345"
    assert retry.bookkeeping_row_id == ""
    assert retry.job_id == ""
    assert observed == ["probe"]
    assert (previous.num_gpus, previous.nodes) == (6, 2)
    assert (retry.num_gpus, retry.nodes) == (6, 2)

    ticket.lane = "optimization"
    monkeypatch.setattr(runner, "_validation_sets", lambda _: [])
    job_row.meta["scheduler_state"] = "COMPLETED"
    assert asyncio.run(contract("inference")).phase == "collect"
    job_row.meta["inference_execution_retry"] = {"execution_attempt": 1, "reason": "verified output loss"}
    assert asyncio.run(contract("inference")).phase == "submit"
    # A completed process is not proof of completed work for any stage.
    from zevo.engine.run.repair_progress import record_execution_repair
    record_execution_repair(job_row, action="resubmit", reason="corrected launcher never executed", heartbeat_id="collect")
    for stage in ("data", "train", "inference", "evaluation"):
        ticket.agent_id = stage
        retry = asyncio.run(contract(stage))
        assert retry.phase == "submit" and retry.attempt == 2
        assert retry.retry_of_bookkeeping_row_id == job_row.id
        assert retry.num_gpus == 6  # preserve the original resource geometry
        assert observed == ["probe"]
    record_execution_repair(job_row, action="collect", reason="only output parsing needs correction", heartbeat_id="review")
    job_row.meta["scheduler_state"] = "FAILED"
    assert asyncio.run(contract("train")).phase == "collect"
    job_row.meta["scheduler_state"] = "COMPLETED"
    record_execution_repair(job_row, action="resubmit", reason="corrected launcher", heartbeat_id="review")
    job_row.meta.update({"execution_attempt": 2, "retry_of_bookkeeping_row_id": "request-0", "retry_of_job_id": "12344"})
    assert asyncio.run(contract("inference")).phase == "collect"  # authorization was for attempt 1 only
    # Walltime is an execution continuation even when exit=0 and repair budget
    # is exhausted. It must receive a new submit contract on the same ticket.
    ticket.agent_id = "train"
    ticket.status = "queued"
    ticket.repair_attempts = runner.MAX_REPAIR_ATTEMPTS + 1
    job_row.meta["training_continuation"] = {
        "verified": True, "source_resource_id": job_row.id, "ticket_id": ticket.id,
    }
    continued = asyncio.run(contract())
    assert continued.phase == "submit"
    assert continued.attempt == 3
    assert continued.retry_of_bookkeeping_row_id == job_row.id
    assert continued.previous_execution["scheduler_state"] == "COMPLETED"
    job_row.meta.pop("training_continuation")
    ticket.status = "repairing"
    job_row.meta["scheduler_state"] = "FAILED"

    job_row.meta.update({
        "execution_attempt": runner.MAX_REPAIR_ATTEMPTS + 1,
        "retry_of_bookkeeping_row_id": "request-1",
        "retry_of_job_id": "12345",
    })
    ticket.repair_attempts = runner.MAX_REPAIR_ATTEMPTS + 1
    exhausted = asyncio.run(contract())
    assert exhausted.phase == "collect"
    assert exhausted.attempt == runner.MAX_REPAIR_ATTEMPTS + 1
    # User-directed replacements are independent of the automatic repair budget.
    ticket.status = "queued"
    ticket._restart_instruction_id = "instruction-1"
    job_row.meta["scheduler_state"] = "COMPLETED"
    replacement = asyncio.run(contract())
    assert replacement.phase == "submit"
    assert replacement.attempt == runner.MAX_REPAIR_ATTEMPTS + 2
    assert replacement.restart_instruction_id == "instruction-1"
    assert ticket.repair_attempts == runner.MAX_REPAIR_ATTEMPTS + 1


@pytest.mark.parametrize("capacity", [None, SlurmCapacitySnapshot((1,), 1)])
def test_explicit_gpu_request_is_not_shrunk_by_capacity(capacity):
    selection = plan_stage_resources(
        stage="inference", base_model="org/7B",
        info=_cluster_info(constraints=_partial_node_constraints()),
        maximum_gpus=4, requested_gpus=4, live_capacity=capacity,
    )
    assert selection.num_gpus == 4
    assert selection.estimated_gpus == 1


def test_measurement_attempt_submits_again_then_collects_only_the_new_job(tmp_path, monkeypatch):
    from zevo.db import Run
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    path = tmp_path / 'device_info.json'
    path.write_text(info.model_dump_json())
    row = SimpleNamespace(id='previous', instance_id='123', gpu_count=4, status='released',
                          meta={'nodes': 1, 'scheduler_state': 'COMPLETED', 'execution_attempt': 7})
    async def latest(*args):
        return row
    monkeypatch.setattr(runner, '_latest_slurm_resource_request', latest)
    ticket = SimpleNamespace(id='infer-1', run_id='run-1', lane='optimization', status='running',
                             payload={'base_model': 'org/7B'})
    run = Run(gpu_provider='cluster', num_gpus=4, holdout={}, lifecycle={
        'token_budget_remeasurements': [{'id': 'revision', 'status': 'running', 'reuse_tickets': True,
            'cohort': [{'inference_id': ticket.id, 'inference_attempt': {
                'revision': 'revision', 'previous_resource_id': row.id}}]}]})
    async def contract():
        return await runner._slurm_stage_job_contract(
            run=run, ticket=ticket, work_dir=str(tmp_path), filename='predict.sbatch',
            device_info_path=str(path), session=None, stage='inference')
    submit = asyncio.run(contract())
    assert submit.phase == 'submit'
    assert submit.attempt == 8
    assert submit.retry_of_bookkeeping_row_id == 'previous'
    assert '/attempt-8/' in submit.remote_script_path
    # Once committed, this same revision collects attempt 8 rather than
    # repeatedly resubmitting the already completed attempt 7 or 8.
    row.id = 'new'
    row.instance_id = '124'
    row.meta = {**row.meta, 'execution_attempt': 8,
                'retry_of_bookkeeping_row_id': 'previous', 'retry_of_job_id': '123'}
    collect = asyncio.run(contract())
    assert collect.phase == 'collect'
    assert collect.attempt == 8
    assert collect.job_id == '124'


def test_explicit_gpu_request_rejects_limits():
    with pytest.raises(ValueError, match="Run maximum"):
        plan_stage_resources(
            stage="inference", base_model="org/7B",
            info=_cluster_info(constraints=_partial_node_constraints()),
            maximum_gpus=2, requested_gpus=4,
        )
    with pytest.raises(ValueError, match="cluster constraints"):
        plan_stage_resources(
            stage="inference", base_model="org/7B",
            info=_cluster_info(plan_gpus=4, constraints=_beta_constraints()),
            maximum_gpus=4, requested_gpus=2,
        )


def test_instruction_replacement_replans_one_gpu_to_four_and_survives_repair(tmp_path, monkeypatch):
    from zevo.db import Run
    from zevo.engine.run import steering
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    path = tmp_path / "device_info.json"
    path.write_text(info.model_dump_json())
    row = SimpleNamespace(
        id="old", instance_id="123", gpu_count=1, status="failed",
        meta={"nodes": 1, "scheduler_state": "FAILED", "execution_attempt": 1,
              "superseded_by_instruction_id": "instruction-1"},
    )
    async def latest(*args):
        return row
    async def probe(*args):
        raise OSError("capacity unavailable")
    async def request(*args):
        return 4
    monkeypatch.setattr(steering, "requested_slurm_gpus", request)
    monkeypatch.setattr(runner, "_latest_slurm_resource_request", latest)
    monkeypatch.setattr(runner, "probe_slurm_capacity", probe)
    ticket = SimpleNamespace(
        id="infer-1", run_id="run-1", lane="optimization", status="running",
        repair_attempts=4, payload={"base_model": "org/7B"},
    )
    contract = asyncio.run(runner._slurm_stage_job_contract(
        run=Run(gpu_provider="cluster", num_gpus=4, max_queue_wait_hours=24, holdout={}),
        ticket=ticket, work_dir=str(tmp_path), filename="predict.sbatch",
        device_info_path=str(path), session=object(), stage="inference",
    ))
    assert contract.phase == "submit"
    assert contract.num_gpus == 4
    assert contract.previous_execution["num_gpus"] == 1
    assert contract.restart_instruction_id == "instruction-1"



def test_generated_python_static_gate_catches_undefined_names(tmp_path) -> None:
    script = tmp_path / "train.py"
    script.write_text(
        "def main():\n"
        "    return retention['strategy']\n",
        encoding="utf-8",
    )
    assert runner._python_undefined_name_problem(str(script)) == (
        "generated Python references undefined names: retention"
    )


def test_generated_python_static_gate_accepts_imports_and_builtins(tmp_path) -> None:
    script = tmp_path / "predict.py"
    script.write_text(
        "import json\n"
        "def main(value):\n"
        "    return len(json.dumps(value))\n",
        encoding="utf-8",
    )
    assert runner._python_undefined_name_problem(str(script)) == ""


def test_inference_stage_contract_uses_prepared_suite_size(tmp_path, monkeypatch) -> None:
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    path = tmp_path / "device_info.json"
    path.write_text(info.model_dump_json(), encoding="utf-8")
    run = SimpleNamespace(
        gpu_provider="cluster", num_gpus=8, max_queue_wait_hours=24,
        holdout={"test_sets": [
            {"name": f"test-{index}", "n_rows": 2000} for index in range(8)
        ]},
    )
    ticket = SimpleNamespace(
        id="infer-run-001", run_id="run-1", lane="held_out_test",
        payload={"base_model": "org/32B"},
    )

    async def latest(*_args):
        return None

    async def probe(_info):
        return SlurmCapacitySnapshot((4, 4), 8)

    monkeypatch.setattr(runner, "_latest_slurm_resource_request", latest)
    monkeypatch.setattr(runner, "probe_slurm_capacity", probe)
    contract = asyncio.run(runner._slurm_stage_job_contract(
        run=run, ticket=ticket, work_dir=str(tmp_path), filename="predict.sbatch",
        device_info_path=str(path), session=None, stage="inference",
    ))
    assert (contract.num_gpus, contract.estimated_gpus) == (4, 1)
    assert "8 member(s), 16000 known row(s)" in contract.resource_plan_rationale

@pytest.mark.parametrize('stage', ['data', 'train', 'inference', 'evaluation'])
@pytest.mark.parametrize('state,code,retry', [
    ('TIMEOUT', '0:0', True), ('PREEMPTED', '0:0', True),
    ('FAILED', '75:0', True), ('DEADLINE', '0:0', True),
    ('CANCELLED', '0:15', False),
])
def test_allocation_interruption_builds_replacement_contract(tmp_path, monkeypatch, stage, state, code, retry):
    info = _cluster_info(plan_gpus=4, constraints=_partial_node_constraints())
    path = tmp_path / 'device_info.json'
    path.write_text(info.model_dump_json())
    from zevo.db.models import Run
    run = Run(id='run-1', gpu_provider='cluster', num_gpus=8, max_queue_wait_hours=24, holdout={})
    ticket = SimpleNamespace(id='stage-001', run_id='run-1', agent_id=stage,
        status='repairing', repair_attempts=1, lane='optimization',
        payload={'base_model': 'org/32B', 'training_method_pin': 'sft'})
    row = SimpleNamespace(id='previous-row', instance_id='12345', gpu_count=4,
        status='released', meta={'scheduler_state': state, 'scheduler_exit_code': code,
            'execution_attempt': 1, 'nodes': 1, 'gpus_per_node': 4,
            'remote_workdir': '/remote/stage-001/attempt-1',
            'remote_script': '/remote/stage-001/attempt-1/job.sbatch',
            'status_path': '/remote/stage-001/attempt-1/status'})
    async def latest(*_args):
        return row
    async def probe(*_args):
        return SlurmCapacitySnapshot((4,), 4)
    monkeypatch.setattr(runner, '_latest_slurm_resource_request', latest)
    monkeypatch.setattr(runner, 'probe_slurm_capacity', probe)
    contract = asyncio.run(runner._slurm_stage_job_contract(run=run, ticket=ticket,
        work_dir=str(tmp_path), filename='job.sbatch', device_info_path=str(path),
        session=None, stage=stage))
    assert contract.phase == ('submit' if retry else 'collect')
    assert contract.attempt == (2 if retry else 1)
    if retry:
        assert contract.retry_of_job_id == '12345'
        assert contract.retry_of_bookkeeping_row_id == 'previous-row'
