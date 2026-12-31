"""Ticket heartbeat runner.

Responsibility: take one immutable execution Ticket from the DB and run it
through one driver heartbeat. Configuration choices are persisted as YAML
artifacts, not as hidden conversation state or a second planning activation.

Execution goes through the identity.md + Driver
abstraction (so drivers — claude_cli / codex_cli / bedrock / openrouter /
stub — are swappable).

API:
    await run_ticket(session, ticket_id) -> Ticket (with status updated)

Side effects (all in Postgres):
    - heartbeat_runs row (start/finish/exit_code/stdout_path)
    - execution_events rows (one logical phase/progress reading; replays merge)
    - heartbeat_results row (the validated structured output)
    - WorkProduct rows for verified result artifact paths
    - ticket.status updated to 'succeeded' or 'failed', summary set

The runner is intentionally agnostic of the scheduler. The daemon may process
ready tickets from different Runs concurrently; the workflow inside one Run
remains serial. `agent run` calls it for one ticket on demand.
"""
from __future__ import annotations

import ast
import asyncio
import builtins
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import sys
import symtable
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal




def _warn(where: str, exc: BaseException) -> None:
    """Log a swallowed exception so we never silently drop errors.

    Background tasks (event flusher, cancel poller, queue puts) all
    use this — they can't raise without taking the whole heartbeat
    down, but they MUST leave a stderr trace so operators can diagnose
    missing transcript events or stuck cancels.
    """
    print(f"[runner.{where}] WARN: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)

from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from zevo.contracts.training_selection import get_selected_training_method
from zevo.paths import work_dir_root as paths_work_dir_root
from zevo.api.artifacts import host_path
from zevo.providers import resolve_ssh_key
from zevo.providers.aws_ec2 import aws_credentials_present
from zevo.engine.agent.loader import AgentBlueprint, REPO_ROOT, load_agent
from zevo.engine.run.activation_failure import ACTIVATION_KEY, track_activation_failures
from zevo.engine.agent.memory import (
    applicability_for,
    memory_environment,
    load_memory_context,
    persist_memory_updates,
)
from zevo.db import (
    AgentWakeupRequest,
    ExecutionEvent,
    HeartbeatResult,
    HeartbeatRun,
    InfraInstance,
    Run,
    RunInstruction,
    SshHost,
    Ticket,
    TicketMessage,
    TicketNotice,
    TranscriptEvent,
    WorkProduct,
)
from zevo.engine.agent.drivers import Driver, get_driver
from zevo.engine.observe.live_markers import LiveMarkerReader
from zevo.engine.observe.markers import scan_text
from zevo.engine.cost.live_usage import LiveUsage, persist_usage
from zevo.contracts.inference_core import inference_core, validate_inference_core
from zevo.engine.run.remeasurement import validation_generation_reports
from zevo.engine.run.scheduler.bindings import input_path, resolve_input_bindings
from zevo.engine.remote_transfer import (
    build_download_command,
    build_upload_commands,
    ssh_base_args,
)
from zevo.engine.observe.score_monitor import extract_score, materialize_metrics_artifact
from zevo.engine.run.adaptive_training import checkpoint_orchestration_context
from zevo.engine.run.repair_progress import execution_retry_authorized, collect_repair_authorized, record_execution_repair
from zevo.engine.observe.run_metrics import (
    baseline_and_best_test,
    upsert_history_fact,
    validation_best_score,
)
from zevo.engine.method.score_direction import is_better
from zevo.engine.run.failure_policy import (
    MAX_REPAIR_ATTEMPTS,
    MAX_UNCHANGED_FAILURES,
    PAYLOAD_VALIDATION_FAILURE_SIGNATURE,
    classify_failure,
    FailureBoundary,
    FailureContext,
    FailureOrigin,
    repair_instruction,
)
from zevo.engine.run.resource_planning import plan_stage_resources
from zevo.engine.run.slurm_capacity import probe_slurm_capacity
from zevo.engine.run.steering import instruction_gate_active
from zevo.engine.observe import transcript_bus
from zevo.engine.artifact_validation import (
    materialize_system_scoring_artifacts,
    sanitize_training_against_scoring,
    semantic_record_fingerprints,
    scoring_record_shingles,
    validate_data_artifacts,
    validate_prediction_artifacts,
)
from zevo.engine.remote_datasets import looks_like_hub_id
from zevo.engine.remote_training_data import (
    RemoteDatasetSpec,
    build_remote_training_package,
    load_remote_dataset_receipt,
    load_remote_dataset_spec,
    load_remote_training_package,
    remote_source_fingerprint,
)

# Schema imports + per-task-type adapters live here so the runner can
# build the right TypedInput from the ticket.payload dict.
from zevo.contracts.data import (
    DataRecipe,
    DataTaskInput,
    DataResult,
    HoldoutDataSuiteMemberInput,
    InferenceDataProfile,
    data_recipe_signature,
    load_data_recipe,
)
from zevo.contracts.evaluation import (
    EvaluationTaskInput, EvaluationResult, EvaluationSuiteMemberInput,
)
from zevo.contracts.train import (
    LossSeriesSummary,
    TrainingDiagnostics,
    TrainExecutionContract,
    TrainTaskInput,
    TrainResult,
    TrainerValidationDataset,
)
from zevo.contracts.freeform import FreeformInput
from zevo.contracts.length_calibration import validate as validate_length_calibration
from zevo.contracts.inference import (
    InferenceSuiteMemberInput,
    InferenceTaskInput,
    InferenceResult,
    load_generation_diagnostics,
    summarize_generation_diagnostics,
)
from zevo.contracts.infrastructure import (
    CreateInfraInstanceBody,
    GpuLeaseGrant,
    GpuLeaseRequest,
    InfraInstanceDTO,
    InfraTaskInput,
    InfraResult,
    InfrastructureDeviceInfo,
    PatchInfraInstanceBody,
    SlurmStageJobContract,
    SLURM_STATUS_FILENAME,
    slurm_lifecycle_prologue,
    slurm_runtime_prologue,
    validate_device_info,
)
from zevo.engine.run.workload_execution import bind_progress, register_execution, classify_event
from zevo.db import WorkloadExecution
from zevo.engine.run.benchmark_telemetry import (
    benchmark_id as benchmark_member_id,
    benchmark_progress_phase,
    canonical_benchmark_marker,
    is_workload_progress,
)
from zevo.contracts.configuration import (
    InferenceRunConfig,
    TrainRunConfig,
    file_sha256,
    load_inference_config,
    load_train_config,
    inference_mapping_contract,
    train_method_contracts,
    validate_adaptive_vllm_memory_config,
    validate_cluster_train_config,
    validate_train_stage_shape,
)
from zevo.contracts.model_registry import (
    RegisterTaskInput,
    RegisterResult,
    RegistryEntry,
    model_tag_for_run,
    validate_registry_entry,
)
from zevo.contracts.orchestrator import (
    OrchestratorTaskInput,
    PatchRunRequest,
    SupervisorAction,
)
from zevo.contracts.tickets import (
    ArtifactBinding,
    CreateTicketBody,
    CreateTicketResponse,
    RunMode,
    TERMINAL_RUN_STATUSES,
    TERMINAL_TICKET_STATUSES,
    validate_stored_payload,
    specialist_request_payload_schemas,
    specialist_input_binding_contracts,
    specialist_stored_payload_schemas,
)


# --------------------- payload adapters ----------------------------------
# Each adapter converts the orchestrator's payload dict (stored as JSONB
# in tickets.payload) into the typed input the agent expects. The shape
# is dictated by the orchestrator's platform.md cheat-sheet; mismatches
# between cheat-sheet and Pydantic schemas are an ongoing risk. The `_require`
# helper turns any future drift into a readable
# error instead of a bare KeyError deep in stack.

def _require(payload: dict, key: str, ticket: Ticket):
    """Return payload[key] or raise with a message naming the agent, the
    ticket, the missing key, and the actual payload keys."""
    if key not in payload:
        raise KeyError(
            f"{ticket.agent_id} ticket {ticket.id!r} payload missing "
            f"required field {key!r}. Got keys: {sorted(payload.keys())}"
        )
    return payload[key]


def _customization_kwargs(customization: dict) -> dict:
    """Pass the stored per-Agent customization through without renaming it."""
    return {"customization": dict(customization or {})}


def _canonical_data_source_identity(payload: dict) -> str:
    """Return the engine-owned display identity for one Data source.

    Explicit local/Hugging Face sources retain their submitted identity, with
    only the repository's single container-to-host path conversion applied.
    A free-form acquisition query is represented by a stable digest so prose,
    whitespace, or secrets do not leak into model lineage.
    """
    source = str(
        payload.get("dataset_source") or payload.get("dataset") or ""
    ).strip()
    if source:
        return host_path(source)
    query = str(payload.get("data_query") or "").strip()
    if query:
        digest = hashlib.sha256(query.encode("utf-8")).hexdigest()
        return f"query:sha256:{digest}"
    return ""


def _max_training_rows(run: Run) -> int:
    """The Run-level Training row cap the user typed, or 0 for none."""
    try:
        return max(0, int((run.decision_pins or {}).get("max_training_rows") or 0))
    except (TypeError, ValueError):
        return 0


def check_training_row_selection(
    recipe: DataRecipe, *, iteration: int, max_training_rows: int, n_rows_out: int,
) -> None:
    """Enforce the user's row cap at every iteration.

    Initial Data may select, filter, sample or weight Training rows. The recipe
    records those choices; iteration zero does not impose a separate ban.
    """
    if max_training_rows > 0 and n_rows_out > max_training_rows:
        raise ValueError(
            f"DataResult.n_rows_out={n_rows_out} exceeds the Run's "
            f"max_training_rows={max_training_rows}"
        )


def _same_local_file(left: str, right: str) -> bool:
    """Whether two reported local paths identify byte-identical files."""
    if not left or not right:
        return False
    try:
        left_path = Path(left)
        right_path = Path(right)
        if left_path.resolve() == right_path.resolve():
            return True
        return (
            left_path.is_file()
            and right_path.is_file()
            and file_sha256(left_path) == file_sha256(right_path)
        )
    except OSError:
        return False


def _build_data_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str, run: Run,
    specialist_context: dict | None = None,
) -> BaseModel:
    held_out = ticket.lane == "held_out_test"
    operation = str(_require(payload, "operation", ticket))
    if operation == "scope_problem":
        if held_out:
            raise ValueError("Data scope_problem runs on the optimization lane only")
        return _build_scoping_input(ticket, payload, work_dir, specialist_context)
    expected_operation = "prepare_holdout_data" if held_out else "prepare_run_data"
    if operation != expected_operation:
        raise ValueError(
            f"Data payload operation={operation!r} conflicts with lane={ticket.lane!r}; "
            f"expected {expected_operation!r}"
        )
    dataset = "" if held_out else str(payload.get("dataset") or "")
    remote_preparation = not held_out and (getattr(run, "mode", "") != "single_stage" or bool(inputs.get("device_info")))
    device_info_path = (
        ""
        if held_out
        else input_path(inputs, "device_info", required=False)
    )
    if remote_preparation and not device_info_path:
        raise ValueError(
            "Training Data requires a purpose=train device_info binding; "
            "provision Infrastructure before preparing training data"
        )
    remote_hf_cache_path = ""
    remote_data_output_dir = ""
    remote_preparation_receipt_path = ""
    if remote_preparation:
        try:
            device_info = InfrastructureDeviceInfo.model_validate_json(
                Path(device_info_path).read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            raise ValueError(
                f"cannot resolve remote Data directories from {device_info_path!r}: {exc}"
            ) from exc
        route = device_info.cluster or device_info.instance
        if route is None:
            raise ValueError(
                "remote Data requires a cluster, instance, or cloud route "
                "with workdir and hf_cache"
            )
        remote_hf_cache_path = str(PurePosixPath(route.hf_cache))
        remote_workdir = PurePosixPath(route.workdir)
        remote_root = (
            remote_workdir.parent
            if remote_workdir.name == str(ticket.run_id or "")
            else remote_workdir
        )
        data_intent_signature = str(payload.get("data_intent_signature") or "")
        remote_data_output_dir = str(
            remote_root / "data" / "runs" / str(ticket.run_id or "")
            / "prepared" / data_intent_signature
        )
        remote_preparation_receipt_path = str(
            PurePosixPath(remote_data_output_dir) / "preparation_receipt.json"
        )
    local_dataset = Path(dataset) if dataset else None
    expected_source_fingerprint = (
        file_sha256(local_dataset)
        if local_dataset is not None and local_dataset.is_file()
        else ""
    )
    recipe_validation_command = (
        "python -m zevo.contracts.data validate-recipe "
        "<absolute-recipe-json-path> <absolute-training-dataset-path>"
    )
    expected_source_identity = (
        "" if held_out else _canonical_data_source_identity(payload)
    )
    if expected_source_identity:
        recipe_validation_command += (
            " --source-identity " + shlex.quote(expected_source_identity)
        )
    if expected_source_fingerprint:
        recipe_validation_command += (
            " --source-file " + shlex.quote(str(local_dataset.resolve()))
        )
    validation_policy = str(payload.get("validation_policy") or "supplied")
    validation_fraction = float(payload.get("validation_fraction", 0.0))
    scoring_set = ""
    answer_fields: list[str] = []
    if held_out:
        scoring_set = str(_require(payload, "scoring_set", ticket))
        answer_fields = list(_require(payload, "answer_fields", ticket))
        artifact_validation_command = (
            "python -m zevo.engine.artifact_validation validate-data"
            f" --operation {shlex.quote(operation)}"
            f" --scoring-source {shlex.quote(scoring_set)}"
            " --questions <absolute-questions-only-path>"
            " --sample-submission <absolute-sample-submission-path>"
            " --profile <absolute-inference-data-profile-path>"
        )
        for answer_field in answer_fields:
            artifact_validation_command += (
                " --answer-field " + shlex.quote(str(answer_field))
            )
    else:
        artifact_validation_command = (
            "python -m zevo.engine.artifact_validation validate-training-data"
            " --training-dataset <absolute-training-dataset-path>"
        )
    remote_spec_validation_command = ""
    if held_out:
        from zevo.holdout_storage import resolve_asset
    if remote_preparation:
        remote_spec_validation_command = (
            "python -m zevo.engine.remote_training_data validate-spec "
            "<absolute-remote-dataset-spec-json-path>"
            " --dataset-id " + shlex.quote(dataset if looks_like_hub_id(dataset) else "")
            + " --dataset-split " + shlex.quote(str(payload.get("dataset_split") or "train"))
            + " --dataset-config " + shlex.quote(str(payload.get("dataset_config") or ""))
            + " --training-method " + shlex.quote(str(payload.get("training_method") or ""))
            + " --source-identity " + shlex.quote(expected_source_identity)
            + " --source-fingerprint " + shlex.quote(expected_source_fingerprint)
        )
    if remote_preparation:
        # This command executes on the data host with uploaded control artifacts.
        artifact_validation_command = (
            "python <remote-helper-path> check-prepared"
            " --data-intent-signature " + shlex.quote(str(payload.get("data_intent_signature") or ""))
            + " --spec <remote-spec-path> --recipe <remote-recipe-path>"
            " --prepare-script <remote-prepare-script-path>"
            " --dataset <absolute-remote-training-dataset-path>"
            " --profile <absolute-remote-data-profile-path>"
            " --receipt " + shlex.quote(remote_preparation_receipt_path)
        )
        recipe_validation_command = remote_spec_validation_command
    return DataTaskInput(
        ticket_id=ticket.id,
        **_customization_kwargs(ticket.customization or {}),
        run_context=dict(specialist_context or {}),
        operation=operation,
        run_id=str(ticket.run_id or ""),
        test_set_name=(
            str(payload.get("test_set_name") or "test") if held_out else ""
        ),
        dataset_source="" if held_out else str(payload.get("dataset_source") or ""),
        dataset=dataset,
        dataset_split="" if held_out else str(payload.get("dataset_split") or ""),
        dataset_config="" if held_out else str(payload.get("dataset_config") or ""),
        data_query="" if held_out else str(payload.get("data_query") or ""),
        expected_source_identity=expected_source_identity,
        training_method="" if held_out else str(payload.get("training_method") or ""),
        branch_transition=(
            {} if held_out else dict(payload.get("branch_transition") or {})
        ),
        recipe_intent=(
            {} if held_out else dict(payload.get("recipe_intent") or {})
        ),
        max_training_rows=0 if held_out else _max_training_rows(run),
        data_intent_signature=(
            "" if held_out else str(payload.get("data_intent_signature") or "")
        ),
        expected_source_fingerprint=(
            "" if held_out else expected_source_fingerprint
        ),
        data_recipe_schema=DataRecipe.model_json_schema(),
        data_recipe_validation_command=recipe_validation_command,
        artifacts_validation_command=artifact_validation_command,
        validation_policy=validation_policy,
        validation_fraction=validation_fraction,
        scoring_set=scoring_set,
        answer_fields=answer_fields,
        metric_type=(
            str(payload.get("metric_type") or "builtin") if held_out else "builtin"
        ),
        metric=(str(payload.get("metric") or "") if held_out else ""),
        evaluation_script=(
            str(payload.get("evaluation_script") or "") if held_out else ""
        ),
        evaluator_sha256=(
            str(payload.get("evaluator_sha256") or "") if held_out else ""
        ),
        sample_submission=(
            str(payload.get("sample_submission") or "") if held_out else ""
        ),
        suite_members=(
            [
                HoldoutDataSuiteMemberInput(
                    name=str(item["name"]),
                    scoring_set=resolve_asset(str(item["test_set"])),
                    answer_fields=list(item["answer_fields"]),
                    sample_submission=resolve_asset(str(item["sample_submission"])),
                )
                for item in _heldout_test_sets(run)
                if not item.get("public")
                and item["name"] != str(payload.get("test_set_name") or "")
            ]
            if held_out else []
        ),
        configuration_suggestions=(
            {} if held_out else dict(payload.get("configuration_suggestions") or {})
        ),
        configuration_pins=(
            {} if held_out else dict(payload.get("configuration_pins") or {})
        ),
        work_dir=work_dir,
        device_info_path=device_info_path,
        remote_data_helper_path=(
            "" if not remote_preparation else str(
                Path(__file__).resolve().parents[1] / "remote_training_data.py"
            )
        ),
        remote_dataset_spec_schema=(
            {} if not remote_preparation else RemoteDatasetSpec.model_json_schema()
        ),
        remote_dataset_spec_validation_command=remote_spec_validation_command,
        remote_hf_cache_path=remote_hf_cache_path,
        remote_data_output_dir=remote_data_output_dir,
        remote_preparation_receipt_path=remote_preparation_receipt_path,
        remote_required_environment=(
            {
                "ZEVO_RUN_ID": str(ticket.run_id or ""),
                "ZEVO_TICKET_ID": ticket.id,
                "RUN_ID": str(ticket.run_id or ""),
                "TICKET_ID": ticket.id,
            }
            if remote_preparation else {}
        ),
        secret_environment_names=(
            ["HF_TOKEN"]
            if remote_preparation
            and os.environ.get("HF_TOKEN", "").strip()
            else []
        ),
        slurm_job=SlurmStageJobContract(),
    )


def _build_scoping_input(
    ticket: Ticket, payload: dict, work_dir: str,
    specialist_context: dict | None = None,
) -> BaseModel:
    """The Auto-mode work order: derive the scoring contract from the objective.

    Nothing about metric or scoring set is stamped here — deriving them IS the
    task. Training pins and hints are intentionally withheld as well: Auto
    replaces Test setup, and evaluation must not adapt itself to a proposed
    optimization configuration. The agent receives only the objective,
    optional Test query, constraints, exact ScopingResult schema, and its
    output validator.
    """
    from zevo.contracts.orchestrator import BUILTIN_METRICS
    from zevo.contracts.scoping import ScopingResult
    from zevo.engine.method.validation_split import (
        FRACTION, MIN_FINAL_TEST_ROWS, MIN_VALIDATION_ROWS,
    )

    return DataTaskInput(
        ticket_id=ticket.id,
        **_customization_kwargs(ticket.customization or {}),
        # Generic specialist context contains agent_objective and other
        # optimization evidence. Do not let that become an indirect channel
        # around the evaluation-only scope above.
        run_context={},
        operation="scope_problem",
        run_id=str(ticket.run_id or ""),
        task_objective=str(payload.get("task_objective") or ""),
        test_query=str(payload.get("test_query") or ""),
        test_benchmark=dict(payload.get("test_benchmark") or {}),
        max_test_rows=int(payload.get("max_test_rows") or 0),
        constraints=[str(c) for c in (payload.get("constraints") or [])],
        # Facts the agent otherwise greps out of /app/src at runtime (run
        # b37b423c: 24 read calls into eval_metrics.py and split_settlement.py).
        builtin_metrics=sorted(BUILTIN_METRICS),
        validation_split_policy={
            "fraction": FRACTION,
            "min_validation_rows": MIN_VALIDATION_ROWS,
            "min_final_test_rows": MIN_FINAL_TEST_ROWS,
        },
        scoping_result_schema=ScopingResult.model_json_schema(),
        scoping_result_validation_command=(
            "python -m zevo.contracts.scoping validate <absolute-scoping-result-json-path>"
        ),
        data_recipe_schema=DataRecipe.model_json_schema(),
        data_recipe_validation_command="(not used by scope_problem)",
        artifacts_validation_command="(not used by scope_problem)",
        work_dir=work_dir,
    )


def _answer_fields(holdout: dict, lane: str) -> list[str]:
    """Return the canonical ground-truth fields for one scoring lane."""
    return list(holdout.get(f"{lane}_answer_fields") or [])


def _validation_files(holdout: dict) -> tuple[str, str]:
    """Return Validation's settled evaluator and submission shape."""
    script = str(holdout.get("validation_evaluation_script") or "")
    submission = str(holdout.get("validation_sample_submission") or "")
    return script, submission


def _validation_sets(run_or_holdout: Run | dict) -> list[dict[str, Any]]:
    """Return mutable copies of the Run's Validation contracts.

    New Runs carry one member for every benchmark that could safely donate a
    deterministic 20% split. The scalar fallback keeps explicit Validation and
    already-created Runs usable without letting new code invent a second
    interpretation of those fields.
    """
    holdout = (
        dict(run_or_holdout.holdout or {})
        if isinstance(run_or_holdout, Run)
        else dict(run_or_holdout or {})
    )
    raw = list(holdout.get("validation_sets") or [])
    if raw:
        return [dict(item) for item in raw]
    validation_set = str(holdout.get("validation_set") or "")
    if not validation_set:
        return []
    return [{
        "name": "validation",
        "validation_set": validation_set,
        "inference_query": str(holdout.get("validation_inference_query") or ""),
        "sample_submission": str(holdout.get("validation_sample_submission") or ""),
        "metric_type": str(holdout.get("validation_metric_type") or "builtin"),
        "metric": "",
        "metric_direction": "max",
        "answer_fields": list(holdout.get("validation_answer_fields") or []),
        "evaluation_script": str(holdout.get("validation_evaluation_script") or ""),
        "evaluator_sha256": str(holdout.get("validation_evaluator_sha256") or ""),
        "public": str(holdout.get("validation_public") or ""),
        "inference_data_profile": str(holdout.get("inference_data_profile") or ""),
        "source": str(holdout.get("validation_source") or "supplied"),
        "n_rows": int(holdout.get("validation_rows") or 0),
    }]


def _num_gpus(run: Run) -> int:
    """Return the Run-level GPU maximum; zero means no upper bound."""
    return max(0, int(run.num_gpus or 0))


# The payload keys a stage may fill in from what it actually ran. Restricted on
# purpose: `__CONFIG__` also carries things that are not ticket inputs (a sample
# prompt, row counts, a timestamp), and copying those in would turn the payload
# from "the ticket" into "a second transcript".
def _pin_cloud_backend(available: list[str], pinned: str) -> list[str]:
    """Apply a Run's cloud_backend pin to the credentialed backends.

    A pin names the only backend the Run may rent on. Run 0869b205 (2026-10-15)
    was pinned to AWS, met a one-AZ capacity error there, and the agent fell
    back to Lambda on the same member's other key: a provider the member did
    not choose spent their money. With a pin, the list is exactly that backend;
    a pin with no credential is a configuration error, not a fallback.
    """
    if not pinned:
        return available
    if pinned not in ("vastai", "lambda", "aws"):
        raise ValueError(f"unsupported cloud_backend pin {pinned!r}")
    if pinned not in available:
        raise ValueError(
            f"run pins cloud_backend={pinned!r} but no credential for it is available; "
            "add its key or launch with another backend"
        )
    return [pinned]


async def _build_infra_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str,
    run: Run, session: AsyncSession, specialist_context: dict | None = None,
) -> BaseModel:
    # Runtime ownership lives on Run exactly once and is stamped here.
    provider = str(run.gpu_provider or "instance")
    if provider not in ("cluster", "cloud", "instance"):
        raise ValueError(f"run {ticket.run_id}: unsupported gpu_provider={provider!r}")

    release = payload.get("operation") == "release"
    if release and (getattr(run, "gpu_allocation_mode", None) or "per_stage") == "per_run" and run.status not in TERMINAL_RUN_STATUSES:
        raise ValueError("run-scoped GPU resources are retained until the run ends; complete the run and let the backend release them")
    if not release and provider == "cloud":
        live = (await session.execute(select(InfraInstance).where(
            InfraInstance.run_id == run.id, InfraInstance.provider == "cloud",
            InfraInstance.released_at.is_(None),
        ).limit(1))).scalar_one_or_none()
        if live is not None and live.ticket_id != ticket.id:
            raise ValueError("this Run already owns a cloud instance; reuse its device_info or wait for confirmed stage release")
    cloud_backend = str(payload.get("cloud_backend") or "").strip().lower()
    if cloud_backend not in ("", "vastai", "lambda", "aws"):
        raise ValueError(
            f"ticket {ticket.id}: unsupported cloud_backend={cloud_backend!r}"
        )
    available_cloud_backends: list[str] = []
    preferred_cloud_backend = ""
    if provider == "cloud" and not release:
        if os.environ.get("VASTAI_API_KEY", "").strip():
            available_cloud_backends.append("vastai")
        if (
            os.environ.get("LAMBDA_API_KEY", "").strip()
            or os.environ.get("LAMBDA_CLOUD_API_KEY", "").strip()
        ):
            available_cloud_backends.append("lambda")
        if aws_credentials_present():
            available_cloud_backends.append("aws")
        # A per-run pin (from the launch picker, stored on the run) is the
        # member's instruction: the run rents on that backend or not at all.
        # Without a pin the deployment default is a preference only.
        pinned_cloud_backend = str(run.cloud_backend or "").strip().lower()
        available_cloud_backends = _pin_cloud_backend(available_cloud_backends, pinned_cloud_backend)
        preferred_cloud_backend = (
            pinned_cloud_backend
            or os.environ.get("ZEVO_CLOUD_BACKEND", "").strip().lower()
        )
        if preferred_cloud_backend not in ("", "vastai", "lambda", "aws"):
            raise ValueError(
                "ZEVO_CLOUD_BACKEND must be empty, 'vastai', 'lambda', or 'aws'"
            )

    # Cluster/Instance SSH data comes from the verified profile selected on the
    # Run. Empty ssh_host_id retains the deployment-level .env fallback used by
    # the CLI and existing installations.
    ssh_host = ""
    ssh_port = 0
    ssh_user = ""
    ssh_key_path = ""
    ssh_password_path = ""
    remote_dir = ""
    env_setup = ""
    container_image = ""
    slurm_partition = ""
    slurm_account = ""
    slurm_qos = ""
    if provider in ("cluster", "instance"):
        ssh_host_id = str(run.ssh_host_id or "").strip()
        box = None
        if ssh_host_id:
            box = (await session.execute(
                select(SshHost).where(SshHost.id == ssh_host_id)
            )).scalar_one_or_none()
            if box is None or box.status != "verified":
                raise ValueError(
                    f"infra ticket {ticket.id!r}: ssh_host_id {ssh_host_id!r} "
                    "does not resolve to a verified SSH connection"
                )
            if box.category != provider:
                raise ValueError(
                    f"infra ticket {ticket.id!r}: SSH connection {box.label!r} "
                    f"is {box.category}, not {provider}"
                )

        if box is not None:
            ssh_host = box.host
            ssh_port = box.port
            ssh_user = box.username
            ssh_key_path = box.key_path
            ssh_password_path = box.password_path
            remote_dir = box.remote_dir
            env_setup = box.env_setup
            container_image = box.container_image
        else:
            prefix = provider.upper()
            ssh_host = os.environ.get(f"ZEVO_{prefix}_SSH_HOST", "")
            ssh_port = int(os.environ.get(f"ZEVO_{prefix}_SSH_PORT", "22") or "22")
            ssh_user = os.environ.get(f"ZEVO_{prefix}_SSH_USER", "")
            ssh_password_path = os.environ.get(
                f"ZEVO_{prefix}_SSH_PASSWORD_FILE", ""
            ).strip()
            ssh_key_path = (
                "" if ssh_password_path
                else resolve_ssh_key(f"ZEVO_{prefix}_SSH_KEY")
            )
            remote_dir = os.environ.get(f"ZEVO_{prefix}_REMOTE_DIR", "")
            env_setup = os.environ.get(f"ZEVO_{prefix}_ENV_SETUP", "")
            container_image = os.environ.get(
                f"ZEVO_{prefix}_CONTAINER_IMAGE", ""
            )

        if provider == "cluster":
            slurm_partition = slurm_partition or os.environ.get("ZEVO_CLUSTER_SLURM_PARTITION", "")
            slurm_account = slurm_account or os.environ.get("ZEVO_CLUSTER_SLURM_ACCOUNT", "")
            slurm_qos = slurm_qos or os.environ.get("ZEVO_CLUSTER_SLURM_QOS", "")

    if release or provider in ("cluster", "instance"):
        auto_release = False
    else:
        # System-owned cloud rentals are ephemeral by default. Requiring every
        # planner to remember this boolean turned an
        # omitted optional key into a leaked resource once reconciliation began
        # honoring explicit false.
        auto_release = True

    recovery_plan = next((e.get("resource_plan") for e in (run.lifecycle or {}).get("stage_resource_recoveries", {}).values()
        if e.get("infra_ticket_id") == ticket.id), None)
    if recovery_plan and provider == "cloud":
        backend = recovery_plan.get("cloud_backend")
        if backend not in available_cloud_backends:
            raise ValueError("Recovery requires credentials for the original cloud backend")
        available_cloud_backends = [backend]
        preferred_cloud_backend = backend
    return InfraTaskInput(
        ticket_id=ticket.id,
        run_id=str(ticket.run_id or ""),
        purpose=str(payload.get("purpose") or ""),
        **_customization_kwargs(ticket.customization or {}),
        provider=provider,
        cloud_backend=cloud_backend if provider == "cloud" and release else "",
        available_cloud_backends=available_cloud_backends,
        preferred_cloud_backend=preferred_cloud_backend,
        release=release,
        num_gpus=_num_gpus(run),
        max_queue_wait_hours=float(run.max_queue_wait_hours or 0.0),
        resource_context={**dict(specialist_context or {}), **({"recovery_resource_plan": recovery_plan} if recovery_plan else {})},
        gpu_allocation_mode=getattr(run, "gpu_allocation_mode", None) or "per_stage",
        gpu_lease_request_schema=GpuLeaseRequest.model_json_schema(),
        gpu_lease_grant_schema=GpuLeaseGrant.model_json_schema(),
        infra_instance_create_schema=CreateInfraInstanceBody.model_json_schema(),
        infra_instance_patch_schema=PatchInfraInstanceBody.model_json_schema(),
        infra_instance_response_schema=InfraInstanceDTO.model_json_schema(),
        device_info_schema=InfrastructureDeviceInfo.model_json_schema(),
        gpu_health_helper_path=(
            str(Path(work_dir) / "zevo_gpu_health.py")
            if provider != "cluster" and not release else ""
        ),
        cloud_acquire_helper_path=(
            str(Path(work_dir) / "zevo_cloud_acquire.py")
            if provider == "cloud" and not release else ""
        ),
        remote_env_helper_path=(
            str(Path(work_dir) / "zevo_remote_env.sh")
            if provider != "cluster" and not release else ""
        ),
        device_info_validation_command=(
            "python -m zevo.contracts.infrastructure validate-device "
            "<absolute-device-info-json-path> --run-id "
            f"{shlex.quote(str(ticket.run_id or ''))} --ticket-id "
            f"{shlex.quote(ticket.id)} --provider {shlex.quote(provider)} "
            f"--num-gpus {_num_gpus(run)} --purpose "
            f"{shlex.quote(str(payload.get('purpose') or ''))}"
        ),
        ssh_host=ssh_host,
        ssh_port=ssh_port,
        ssh_user=ssh_user,
        ssh_key_path=ssh_key_path,
        ssh_password_path=ssh_password_path,
        slurm_partition=slurm_partition if provider == "cluster" else "",
        slurm_account=slurm_account if provider == "cluster" else "",
        slurm_qos=slurm_qos if provider == "cluster" else "",
        instance_id=payload.get("instance_id", ""),
        auto_release=auto_release,
        remote_dir=remote_dir,
        env_setup=env_setup,
        container_image=container_image if provider == "cluster" else "",
        work_dir=work_dir,
    )


async def _slurm_stage_job_contract(
    *, run: Run, ticket: Ticket, work_dir: str, filename: str,
    device_info_path: str, session: AsyncSession,
    stage: Literal["data", "train", "inference", "evaluation", "registry"],
    inference_config_path: str = "",
) -> SlurmStageJobContract:
    """Stamp a new submission or the newest backend-observed Slurm job."""
    cluster = str(run.gpu_provider or "instance") == "cluster"
    try:
        info = InfrastructureDeviceInfo.model_validate_json(
            Path(device_info_path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"cannot resolve GPU plan from {device_info_path!r}: {exc}"
        ) from exc
    expected_provider = str(run.gpu_provider or "instance")
    if info.provider != expected_provider:
        raise ValueError(
            f"stage provider {expected_provider!r} differs from Infrastructure "
            f"provider {info.provider!r}"
        )
    if not cluster and stage != "registry":
        from zevo.db import GpuLease
        if expected_provider == "instance":
            recorded = list((await session.execute(select(GpuLease).where(
                GpuLease.run_id == run.id,
            ))).scalars().all())
            if recorded and not any(row.released_at is None for row in recorded):
                raise ValueError("GPU lease has been released; provision a fresh device_info before the next stage")
            live_cards = [row for row in recorded if row.released_at is None]
            if live_cards and (
                {row.gpu_index for row in live_cards} != {device.index for device in info.gpu.devices}
                or any(row.ticket_id and row.ticket_id != info.ticket_id for row in live_cards)
            ):
                raise ValueError("GPU lease has been released or replaced; bind the fresh device_info for its exact cards")
        else:
            recorded = list((await session.execute(select(InfraInstance).where(
                InfraInstance.run_id == run.id,
                InfraInstance.instance_id == info.instance_id,
                InfraInstance.provider == "cloud",
            ))).scalars().all())
            if recorded and all(row.released_at is not None for row in recorded):
                raise ValueError("cloud instance has been released; provision a fresh device_info before the next stage")
    maximum_gpus = _num_gpus(run)
    job_row = await _latest_slurm_resource_request(session, ticket)
    meta = dict(job_row.meta or {}) if job_row is not None else {}
    prior_state = str(meta.get("scheduler_state") or "").strip().upper()
    prior_state = prior_state.split()[0].rstrip("+") if prior_state else ""
    prior_attempt = max(1, int(meta.get("execution_attempt") or 1))
    restart_instruction_id = str(getattr(ticket, "_restart_instruction_id", "") or meta.get("superseded_by_instruction_id") or "")
    from zevo.engine.run.remeasurement import restarts_workload
    measurement_restart = restarts_workload(run, ticket.id, job_row.id if job_row is not None else "")
    from zevo.engine.run.steering import requested_slurm_gpus
    requested_gpus = await requested_slurm_gpus(session, ticket.id) if cluster and session is not None else 0
    from zevo.engine.run.adaptive_training import checkpoint_resume_authorized
    checkpoint_resume = checkpoint_resume_authorized(run, ticket, job_row)
    from zevo.engine.run.stage_continuation import authorized as continuation_authorized
    walltime_resume = continuation_authorized(ticket, job_row)
    repair_submission = bool(
        job_row is not None
        and prior_state in _SLURM_TERMINAL_STATES
        and (
            restart_instruction_id or measurement_restart
            or checkpoint_resume or walltime_resume
            or (
                str(getattr(ticket, "status", "")) == "repairing"
                and not collect_repair_authorized(meta)
                and ((prior_state not in {"COMPLETED", "CANCELLED"} and (
                    stage != "evaluation" or resumable_stage_interruption(ticket, job_row)
                )) or (stage == "train" and meta.get("training_completion_repair"))
                    or execution_retry_authorized(meta))
                and int(getattr(ticket, "repair_attempts", 0) or 0) <= MAX_REPAIR_ATTEMPTS
            )
        )
    )
    if cluster and info.cluster is None:
        raise ValueError("cluster stage has no cluster execution route")
    if cluster:
        replan = job_row is None or (repair_submission and bool(restart_instruction_id))
        registered_gpus = int(job_row.gpu_count or 0) if not replan else 0
        registered_nodes = int(meta.get("nodes") or 0) if not replan else 0
        if replan and stage == "registry":
            # Offer the already verified resource envelope without probing or
            # estimating model inference for an optional metadata-only stage.
            # No allocation is claimed until Registry returns a prepared job.
            registered_gpus = info.resource_plan.num_gpus
            registered_nodes = info.resource_plan.nodes
        capacity = None
        capacity_error = ""
        if replan and stage != "registry":
            try:
                capacity = await probe_slurm_capacity(info)
            except (OSError, ValueError) as exc:
                if info.cluster.reservation:
                    raise ValueError(f"Cannot verify Slurm reservation {info.cluster.reservation}: {exc}") from exc
                # A snapshot is only a sizing hint. Slurm can still safely
                # queue the minimum job when the read-only probe is unavailable.
                capacity_error = str(exc)
        inference_suite = (
            _heldout_test_sets(run) if ticket.lane == "held_out_test"
            else _validation_sets(run)
        ) if stage == "inference" else []
        configured_tp = 0
        if stage == "inference" and inference_config_path:
            configured = load_inference_config(inference_config_path)
            configured_tp = int(
                (configured.implementation_config.get("llm_kwargs") or {}).get(
                    "tensor_parallel_size", 1,
                )
            )
        selection = plan_stage_resources(
            stage=stage,
            base_model=str((ticket.payload or {}).get("base_model") or ""),
            training_method=(
                str((ticket.payload or {}).get("training_method_pin") or "")
                if stage == "train" else ""
            ),
            train_use_peft=(
                ((ticket.payload or {}).get("method_config_pins") or {}).get(
                    "use_peft"
                ) if stage == "train" else None
            ),
            info=info,
            live_capacity=capacity,
            capacity_error=capacity_error,
            maximum_gpus=maximum_gpus,
            inference_rows=sum(
                max(0, int(item.get("n_rows") or 0)) for item in inference_suite
            ),
            inference_members=max(1, len(inference_suite)),
            inference_gpus_per_replica=configured_tp,
            train_world_size_pin=(
                int(((ticket.payload or {}).get("configuration_pins") or {}).get(
                    "world_size"
                ) or 0) if stage == "train" else 0
            ),
            registered_gpus=registered_gpus,
            registered_nodes=registered_nodes,
            requested_gpus=requested_gpus,
        )
    else:
        selected_gpus = int(info.resource_plan.num_gpus)
        if selected_gpus < 1 or (maximum_gpus and selected_gpus > maximum_gpus):
            limit = str(maximum_gpus) if maximum_gpus else "unlimited"
            raise ValueError(
                f"Infrastructure selected {selected_gpus} GPUs outside Run maximum {limit}"
            )
        selection = None
        from zevo.engine.run.direct_jobs import contract_for
        return contract_for(info=info, ticket=ticket, work_dir=work_dir, stage=stage,
            previous=job_row, retry=repair_submission, restart_instruction_id=restart_instruction_id)
    per_run_allocation = cluster and (getattr(run, "gpu_allocation_mode", None) or "per_stage") == "per_run"
    if per_run_allocation:
        from zevo.engine.run.allocation_resources import retained_workload_selection
        selection = retained_workload_selection(
            selection, info, stage=stage, maximum_gpus=maximum_gpus,
            requested_gpus=requested_gpus, registered=not replan,
            inference_gpus_per_replica=configured_tp,
            train_world_size_pin=int(((ticket.payload or {}).get("configuration_pins") or {}).get("world_size") or 0),
        )
    status_path = (
        str(PurePosixPath(info.cluster.workdir) / ticket.id / f"attempt-{prior_attempt + 1 if repair_submission else prior_attempt}" / SLURM_STATUS_FILENAME)
        if cluster and info.cluster is not None else ""
    )
    remote_ticket_dir = str(PurePosixPath(status_path).parent) if status_path else ""
    contract = SlurmStageJobContract(
        enabled=cluster,
        restart_instruction_id=restart_instruction_id,
        phase=("submit" if job_row is None or repair_submission else "collect"),
        stage=stage if cluster else "",
        estimated_gpus=selection.estimated_gpus if selection is not None else 0,
        resource_plan_source=selection.source if selection is not None else "",
        resource_plan_rationale=selection.rationale if selection is not None else "",
        script_path=str(Path(work_dir) / filename) if cluster else "",
        remote_work_dir=remote_ticket_dir,
        remote_script_path=(
            str(PurePosixPath(remote_ticket_dir) / filename) if cluster else ""
        ),
        job_name=f"zevo-{ticket.id}" if cluster else "",
        status_path=status_path,
        stdout_path=(
            str(PurePosixPath(remote_ticket_dir) / "slurm-%j.out")
            if cluster else ""
        ),
        stderr_path=(
            str(PurePosixPath(remote_ticket_dir) / "slurm-%j.err")
            if cluster else ""
        ),
        lifecycle_prologue=slurm_lifecycle_prologue(status_path) if cluster else "",
        runtime_prologue=slurm_runtime_prologue() if cluster else "",
        attempt=(prior_attempt + 1 if repair_submission else prior_attempt),
        retry_of_bookkeeping_row_id=(
            job_row.id if repair_submission
            else str(meta.get("retry_of_bookkeeping_row_id") or "")
        ),
        retry_of_job_id=(
            job_row.instance_id if repair_submission
            else str(meta.get("retry_of_job_id") or "")
        ),
        bookkeeping_row_id=(
            job_row.id if job_row is not None and not repair_submission else ""
        ),
        job_id=(
            job_row.instance_id if job_row is not None and not repair_submission else ""
        ),
        scheduler_state=(
            str(meta.get("scheduler_state") or job_row.status).upper()
            if job_row is not None and not repair_submission else ""
        ),
        scheduler_exit_code=(
            str(meta.get("scheduler_exit_code") or "")
            if job_row is not None and not repair_submission else ""
        ),
        scheduler_reason=(
            str(meta.get("scheduler_reason") or "")
            if job_row is not None and not repair_submission else ""
        ),
        num_gpus=(selection.num_gpus if selection is not None else selected_gpus),
        nodes=(selection.nodes if selection is not None else int(info.resource_plan.nodes)),
        max_queue_wait_hours=float(run.max_queue_wait_hours or 0.0),
    )
    if repair_submission:
        previous_status_path = str(meta.get("status_path") or "")
        previous = contract.model_copy(update={
            "num_gpus": int(job_row.gpu_count),
            "nodes": int(meta.get("nodes") or 1),
            "gpus_per_node": int(job_row.gpu_count) // int(meta.get("nodes") or 1),
            "phase": "collect", "attempt": prior_attempt,
            "previous_execution": {}, "restart_instruction_id": "",
            "bookkeeping_row_id": job_row.id, "job_id": job_row.instance_id,
            "scheduler_state": prior_state,
            "scheduler_exit_code": str(meta.get("scheduler_exit_code") or ""),
            "scheduler_reason": str(meta.get("scheduler_reason") or ""),
            "status_path": previous_status_path,
            "stdout_path": str(PurePosixPath(previous_status_path).parent / "slurm-%j.out"),
            "stderr_path": str(PurePosixPath(previous_status_path).parent / "slurm-%j.err"),
            "retry_of_bookkeeping_row_id": str(meta.get("retry_of_bookkeeping_row_id") or ""),
            "retry_of_job_id": str(meta.get("retry_of_job_id") or ""),
            "remote_work_dir": str(meta.get("remote_workdir") or ""),
            "remote_script_path": str(meta.get("remote_script") or ""),
            "lifecycle_prologue": slurm_lifecycle_prologue(previous_status_path),
        })
        contract.previous_execution = previous.model_dump(mode="json")
    return contract



async def _trainer_validation_datasets(
    session: AsyncSession, *, run: Run, base_model: str, inference_config_path: str,
) -> list[TrainerValidationDataset]:
    """Expose Validation metadata without loading or preparing an eval dataset."""
    suite = _validation_sets(run)
    if not suite and (run.holdout or {}).get("validation_dataset"):
        suite = [{
            "name": "validation",
            "validation_set": run.holdout["validation_dataset"],
            "answer_fields": _answer_fields(run.holdout, "validation"),
            "inference_query": str(run.holdout.get("validation_inference_query") or ""),
        }]
    members = []
    for index, item in enumerate(suite):
        name = str(item.get("name") or f"Validation {index + 1}")
        config = await _baseline_suite_config_path(
            session, run=run, base_model=base_model, member_name=name,
        )
        # The bound baseline YAML describes the primary member. This fallback
        # supplies its renderer; it does not select it for Trainer evaluation.
        if not config and index == 0:
            config = inference_config_path
        members.append(TrainerValidationDataset(
            name=name,
            dataset_path=str(item.get("validation_set") or ""),
            answer_fields=list(item.get("answer_fields") or []),
            inference_query=str(item.get("inference_query") or ""),
            inference_config_path=config,
        ))
    return members


async def _build_train_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str, generation_backend: str,
    run: Run, session: AsyncSession, specialist_context: dict | None = None,
) -> BaseModel:
    from zevo.engine.run.adaptive_training import build_validation_contract
    adaptive = await build_validation_contract(session, run, ticket, work_dir)
    context = dict(specialist_context or {})
    resumptions = [stage for stage in (run.lifecycle or {}).get("adaptive_checkpoints", {}).values()
                   if stage["request"]["ticket_id"] == ticket.id and stage.get("resume_queued")]
    if resumptions:
        latest = max(resumptions, key=lambda stage: stage["request"]["step"])
        context["adaptive_resume"] = {**latest["request"],
            "work_dir": str(PurePosixPath(latest["request"]["checkpoint"]).parent),
            "instruction": "Relaunch the same controller with its existing ledger, train command and full plan. Do not reset state, change configuration or run inference/scoring. It consumes the saved metrics and decision, resumes full optimizer state or publishes the selected best checkpoint."}
    iteration = int(ticket.iteration or 0)
    from zevo.engine.method.branch import active_training_method, method_branch_problem
    active_method = active_training_method(run.history or [], before_iteration=iteration)
    branch_problem = method_branch_problem(
        active_method,
        get_selected_training_method(payload),
        pin=str(payload.get("training_method_pin") or ""),
        transition=payload.get("branch_transition"),
    )
    if branch_problem:
        raise ValueError(branch_problem)
    parent_model = payload.get("model_source") == "checkpoint"
    wandb_values = {
        "WANDB_API_KEY": os.environ.get("WANDB_API_KEY", "").strip(),
        "WANDB_ENTITY": os.environ.get("WANDB_ENTITY", "").strip(),
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", "").strip(),
    }
    configured_wandb = {key for key, value in wandb_values.items() if value}
    if configured_wandb and len(configured_wandb) != len(wandb_values):
        missing = sorted(set(wandb_values) - configured_wandb)
        raise ValueError(
            "Weights & Biases configuration is incomplete; set or clear together: "
            + ", ".join(missing)
        )
    wandb_enabled = len(configured_wandb) == len(wandb_values)
    wandb_run_id = f"{str(ticket.run_id or '')[:8]}-{ticket.id}"[:128]
    wandb_url = (
        f"https://wandb.ai/{wandb_values['WANDB_ENTITY']}/"
        f"{wandb_values['WANDB_PROJECT']}/runs/{wandb_run_id}"
        if wandb_enabled else ""
    )
    required_environment = {
        "ZEVO_RUN_ID": str(ticket.run_id or ""),
        "ZEVO_TICKET_ID": ticket.id,
        "RUN_ID": str(ticket.run_id or ""),
        "TICKET_ID": ticket.id,
    }
    if wandb_enabled:
        required_environment.update({
            "WANDB_ENTITY": wandb_values["WANDB_ENTITY"],
            "WANDB_PROJECT": wandb_values["WANDB_PROJECT"],
            "WANDB_RUN_ID": wandb_run_id,
            "WANDB_NAME": f"Zevo {ticket.id}",
            "WANDB_MODE": "online",
        })
    device_info_path = input_path(inputs, "device_info")
    dataset_binding = dict(inputs.get("training_dataset") or {})
    dataset_product = None
    if dataset_binding.get("work_product_id"):
        dataset_product = await session.get(
            WorkProduct, str(dataset_binding["work_product_id"])
        )
    dataset_meta = dict(dataset_product.meta or {}) if dataset_product else {}
    dataset_rows = int(
        dataset_meta.get("training_rows") or dataset_meta.get("n_rows_out") or 0
    )
    if dataset_rows < 1 and getattr(run, "mode", "") == "single_stage" and not dataset_binding.get("source_ticket_id"):
        source_path = input_path(inputs, "training_dataset")
        from zevo.engine.artifact_validation import validate_training_data_artifact
        dataset_rows = validate_training_data_artifact(source_path)
        if file_sha256(source_path) != payload.get("data_signature"):
            raise ValueError("standalone Training dataset changed after request resolution")
    if dataset_rows < 1:
        raise ValueError("bound Training dataset has no verified source-row count")
    dataset_is_remote = str(dataset_meta.get("location") or "") == "remote"
    remote_data_receipt_path = str(
        dataset_meta.get("remote_data_receipt_path") or ""
    )
    slurm_job = await _slurm_stage_job_contract(
        run=run, ticket=ticket, work_dir=work_dir, filename="train.sbatch",
        device_info_path=device_info_path, session=session, stage="train",
    )
    # Contract planning does not allocate GPUs. Verify a changed route before
    # submission, but never block collection of an already completed workload.
    if slurm_job.phase == "submit" and dataset_product is not None:
        data_ticket = await session.get(Ticket, dataset_product.ticket_id)
        if data_ticket is not None and data_ticket.agent_id == "data":
            from zevo.engine.training_data_access import validate_training_data_device
            await validate_training_data_device(
                session, run_id=run.id, data_ticket=data_ticket,
                train_inputs=inputs, data_product=dataset_product, verify_remote=True,
            )
    continuation = None
    if slurm_job.phase == "submit" and slurm_job.attempt > 1:
        prior = await _latest_slurm_resource_request(session, ticket)
        from zevo.engine.run.training_continuation import authorized
        if authorized(ticket, prior):
            from zevo.contracts.train import TrainingContinuation
            proof = prior.meta["training_continuation"]
            continuation = TrainingContinuation(**{key: proof[key] for key in TrainingContinuation.model_fields})
    from zevo.contracts.configuration import current_train_config_schema
    validation_datasets = await _trainer_validation_datasets(
        session, run=run, base_model=str(payload.get("base_model") or ""),
        inference_config_path=input_path(inputs, "inference_config"),
    )
    single_validation = validation_datasets[0] if len(validation_datasets) == 1 else None
    return TrainTaskInput(
        continuation=continuation,
        ticket_id=ticket.id,
        **_customization_kwargs(ticket.customization or {}),
        run_context=context,
        operation="train",
        run_id=str(ticket.run_id or ""),
        iteration=iteration,
        dataset_path=input_path(inputs, "training_dataset"),
        dataset_rows=dataset_rows,
        dataset_is_remote=dataset_is_remote,
        remote_data_receipt_path=remote_data_receipt_path,
        validation_datasets=validation_datasets,
        validation_dataset_path=single_validation.dataset_path if single_validation else "",
        validation_answer_fields=single_validation.answer_fields if single_validation else [],
        data_signature=str(_require(payload, "data_signature", ticket)),
        inference_config_path=input_path(inputs, "inference_config"),
        expected_inference_config_sha256=file_sha256(
            input_path(inputs, "inference_config")
        ),
        train_config_schema=current_train_config_schema(),
        training_method_contracts=train_method_contracts(),
        config_validation_command=(
            "python -m zevo.contracts.configuration validate train "
            "<absolute-yaml-path>"
            f" --source-rows {dataset_rows}"
            + (
                f" --cluster --expected-world-size {slurm_job.num_gpus}"
                f" --expected-nodes {slurm_job.nodes}"
                if slurm_job.enabled and slurm_job.transport == "slurm" else ""
            )
        ),
        gpu_runtime_helper_path=str(Path(work_dir) / "zevo_gpu_runtime.py"),
        response_helper_path=str(Path(work_dir) / "zevo_training_response.py"),
        telemetry_helper_path=str(Path(work_dir) / "zevo_train_telemetry.py"),
        remote_env_helper_path=(
            str(Path(work_dir) / "zevo_remote_env.sh")
            if str(run.gpu_provider or "instance") != "cluster" else ""
        ),
        checkpoint_helper_path=str(Path(work_dir) / "zevo_train_checkpoint.py"),
        first_validation_fraction=payload.get("first_validation_fraction"),
        adaptive_mid_training_evaluation=bool(adaptive),
        adaptive_training_helper_path=str(Path(work_dir) / "zevo_adaptive_training.py") if adaptive else "",
        adaptive_validation_contract_path=adaptive.get("path", ""),
        adaptive_validation_contract_sha256=adaptive.get("sha256", ""),
        execution_contract=TrainExecutionContract(
            required_environment=required_environment,
            secret_environment_names=["WANDB_API_KEY"] if wandb_enabled else [],
            tracking_provider="weights_and_biases" if wandb_enabled else "",
            tracking_url=wandb_url,
            slurm_step_name=f"zevo-{ticket.id}",
        ),
        base_model=_require(payload, "base_model", ticket),
        model_source=str(payload.get("model_source") or "base_model"),
        parent_selection_rationale=str(
            _require(payload, "parent_selection_rationale", ticket)
        ),
        parent_checkpoint_path=(
            input_path(inputs, "parent_checkpoint") if parent_model else ""
        ),
        parent_train_config_path=(
            input_path(inputs, "parent_train_config") if parent_model else ""
        ),
        branch_transition=dict(payload.get("branch_transition") or {}),
        selected_training_method=get_selected_training_method(payload),
        active_training_method=active_method,
        training_method_pin=str(payload.get("training_method_pin") or ""),
        method_config_pins=dict(payload.get("method_config_pins") or {}),
        loss_objective_pins=dict(payload.get("loss_objective_pins") or {}),
        configuration_suggestions=dict(payload.get("configuration_suggestions") or {}),
        configuration_pins=dict(payload.get("configuration_pins") or {}),
        device_info_path=device_info_path,
        slurm_job=slurm_job,
        work_dir=work_dir,
        generation_backend=generation_backend,
    )


def _eval_set_of(payload: dict, ticket: Ticket) -> str:
    """Return the canonical stored ``scoring_set`` for this Ticket."""
    value = str(payload.get("scoring_set") or "").strip()
    if value:
        return value
    raise KeyError(f"ticket {ticket.id!r} has no scoring_set and no Run scoring specification")


async def _baseline_suite_config_path(
    session: AsyncSession, *, run: Run, base_model: str, member_name: str,
    lane: str = "optimization",
) -> str:
    """Find the frozen baseline YAML for one named Validation member."""
    rows = (await session.execute(
        select(WorkProduct, Ticket)
        .join(Ticket, WorkProduct.ticket_id == Ticket.id)
        .where(
            Ticket.run_id == run.id,
            Ticket.agent_id == "inference",
            Ticket.lane == lane,
            Ticket.status.in_(("succeeded", "degraded")),
            WorkProduct.role == "inference_config",
        )
        .order_by(WorkProduct.created_at.desc())
    )).all()
    from zevo.engine.run.remeasurement import is_unpublished_replay
    for product, ticket in rows:
        if is_unpublished_replay(run, ticket):
            continue
        meta = dict(product.meta or {})
        if (
            (str(meta.get("suite_member_name") or "") == member_name
             or (not member_name and meta.get("suite_primary")))
            and str((ticket.payload or {}).get("model_source") or "") == "base_model"
            and str((ticket.payload or {}).get("base_model") or "") == base_model
        ):
            return str(product.path or "")
    return ""


async def _build_validation_suite_members(
    *, ticket: Ticket, payload: dict, work_dir: str, run: Run,
    session: AsyncSession,
) -> list[InferenceSuiteMemberInput]:
    """Bind non-primary Validation benchmarks to one model-scoped job.

    Only the ordinary optimization Inference owns a suite. Engine-created
    legacy mirrors and held-out Test tickets remain single-member work orders.
    """
    from zevo.engine.run.remeasurement import configuration_override, replay_item
    replay = replay_item(run, ticket.id)
    if ticket.lane != "optimization" or (str(payload.get("test_set_name") or "") and not replay):
        return []
    suite = _validation_sets(run)
    if len(suite) <= 1:
        return []

    model_source = str(payload.get("model_source") or "base_model")
    base_model = str(payload.get("base_model") or "")
    source_pins = dict(payload.get("configuration_pins") or {})
    members: list[InferenceSuiteMemberInput] = []
    primary = (replay.get("active_members") or [suite[0]["name"]])[0]
    for index, item in enumerate(suite):
        name = str(item.get("name") or f"Validation {index + 1}")
        if name == primary or name in replay.get("retained", {}):
            continue
        scoring_set = str(item.get("public") or "")
        sample_submission = str(item.get("sample_submission") or "")
        profile = str(item.get("inference_data_profile") or "")
        if not scoring_set or not sample_submission:
            raise ValueError(
                f"Validation suite member {name!r} has no prepared public contract"
            )
        member_pins = dict(source_pins)
        mapping = dict(member_pins.get("inference_config") or {})
        mapping["inference_query"] = str(item.get("inference_query") or "")
        member_pins["inference_config"] = mapping
        config_path = configuration_override(run, ticket, name)
        mode = "reuse" if config_path else "select"
        if model_source == "checkpoint" and not config_path:
            config_path = await _baseline_suite_config_path(
                session, run=run, base_model=base_model, member_name=name,
            )
            if not config_path:
                raise ValueError(
                    f"Validation suite member {name!r} has no baseline inference "
                    "configuration for this model lineage"
                )
            mode = "reuse"
        member_dir = str(Path(work_dir) / "suite" / f"{index:03d}")
        members.append(InferenceSuiteMemberInput(
            name=name,
            benchmark_id=benchmark_member_id("validation", index),
            test_set_name=f"{_VALIDATION_MEMBER_PREFIX}{name}",
            scoring_set=scoring_set,
            sample_submission=sample_submission,
            inference_data_profile_path=profile,
            configuration_mode=mode,
            inference_config_path=config_path,
            predictions_validation_command=(
                "python -m zevo.engine.artifact_validation validate-predictions "
                "--predictions <absolute-predictions-csv-path> "
                f"--questions {shlex.quote(scoring_set)} "
                f"--sample-submission {shlex.quote(sample_submission)}"
            ),
            configuration_pins=member_pins,
            work_dir=member_dir,
        ))
    return members


async def _build_holdout_suite_members(
    *, ticket: Ticket, payload: dict, work_dir: str, run: Run,
    session: AsyncSession,
) -> list[InferenceSuiteMemberInput]:
    """Bind the remaining private Test benchmarks to one held-out job."""
    if ticket.lane != "held_out_test":
        return []
    suite = _heldout_test_sets(run)
    primary_name = str(payload.get("test_set_name") or "")
    if len(suite) <= 1 or not primary_name:
        return []
    primary_index = next((
        index for index, item in enumerate(suite)
        if str(item.get("name") or "") == primary_name
    ), -1)
    if primary_index < 0:
        return []

    from zevo.holdout_storage import resolve_asset

    model_source = str(payload.get("model_source") or "base_model")
    base_model = str(payload.get("base_model") or "")
    source_pins = dict(payload.get("configuration_pins") or {})
    members: list[InferenceSuiteMemberInput] = []
    ordered = [
        (index, item) for index, item in enumerate(suite)
        if index != primary_index
    ]
    from zevo.engine.run.remeasurement import configuration_override, replay_item
    retained = replay_item(run, ticket.id).get("retained", {})
    for position, (index, item) in enumerate(ordered, start=1):
        name = str(item.get("name") or f"Test {index + 1}")
        if name in retained:
            continue
        scoring_set = resolve_asset(str(item.get("public") or ""))
        sample_submission = resolve_asset(
            str(item.get("sample_submission") or "")
        )
        profile = resolve_asset(str(item.get("inference_data_profile") or ""))
        if not scoring_set or not sample_submission:
            raise ValueError(
                f"Test suite member {name!r} has no prepared questions contract"
            )
        member_pins = dict(source_pins)
        mapping = dict(member_pins.get("inference_config") or {})
        mapping["inference_query"] = str(item.get("inference_query") or "")
        member_pins["inference_config"] = mapping
        config_path = configuration_override(run, ticket, name)
        mode = "reuse" if config_path else "select"
        if model_source == "checkpoint" and not config_path:
            config_path = await _baseline_suite_config_path(
                session, run=run, base_model=base_model, member_name=name,
                lane="held_out_test",
            )
            if not config_path:
                raise ValueError(
                    f"Test suite member {name!r} has no baseline inference "
                    "configuration for this model lineage"
                )
            mode = "reuse"
        elif not profile and not config_path:
            raise ValueError(
                f"Test suite member {name!r} has no inference data profile"
            )
        member_dir = str(Path(work_dir) / "suite" / f"{position:03d}")
        members.append(InferenceSuiteMemberInput(
            name=name,
            benchmark_id=benchmark_member_id("test", index),
            test_set_name=name,
            scoring_set=scoring_set,
            sample_submission=sample_submission,
            inference_data_profile_path=profile,
            configuration_mode=mode,
            inference_config_path=config_path,
            predictions_validation_command=(
                "python -m zevo.engine.artifact_validation validate-predictions "
                "--predictions <absolute-predictions-csv-path> "
                f"--questions {shlex.quote(scoring_set)} "
                f"--sample-submission {shlex.quote(sample_submission)}"
            ),
            configuration_pins=member_pins,
            work_dir=member_dir,
        ))
    return members


async def _build_inference_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str, generation_backend: str,
    run: Run, session: AsyncSession, specialist_context: dict | None = None, *, checkpoint_members: list | None = None,
) -> BaseModel:
    # Ticket creation has already resolved the lane's immutable questions-only
    # set and output template. Read the stored work order verbatim; consulting
    # Run state again would make Ticket.payload disagree with what actually ran.
    scoring_set = _eval_set_of(payload, ticket)
    submission = str(payload.get("sample_submission") or "")
    device_info_path = input_path(inputs, "device_info")
    inference_config_path = input_path(
        inputs, "inference_config", required=False,
    )
    shared_core = {}
    if ticket.lane == "held_out_test":
        core_path = input_path(inputs, "shared_inference_config", required=False)
        if not core_path:
            core_path = await _baseline_suite_config_path(
                session, run=run, base_model=_require(payload, "base_model", ticket),
                member_name="", lane="optimization",
            )
        if not core_path:
            raise ValueError("held-out inference requires the Validation baseline core")
        shared_core = inference_core(load_inference_config(core_path))
    suite_members = checkpoint_members if checkpoint_members is not None else (
        await _build_validation_suite_members(
            ticket=ticket, payload=payload, work_dir=work_dir, run=run,
            session=session,
        )
        or await _build_holdout_suite_members(
            ticket=ticket, payload=payload, work_dir=work_dir, run=run,
            session=session,
        )
    )
    frozen_suite = (
        _heldout_test_sets(run) if ticket.lane == "held_out_test"
        else _validation_sets(run)
    )
    primary_name = str(payload.get("test_set_name") or "")
    if primary_name.startswith(_VALIDATION_MEMBER_PREFIX):
        primary_name = primary_name[len(_VALIDATION_MEMBER_PREFIX):]
    from zevo.engine.run.remeasurement import configuration_override
    primary_member = primary_name or (str(frozen_suite[0]["name"]) if frozen_suite else "")
    inference_config_path = (
        (configuration_override(run, ticket, primary_member) if checkpoint_members is None else "") or inference_config_path
    )
    for member in suite_members:
        revised = configuration_override(run, ticket, member.name) if checkpoint_members is None else ""
        if revised:
            member.inference_config_path = revised
            member.configuration_mode = "reuse"
    if shared_core:
        # Align reusable configs before freezing inputs or submitting GPU work.
        # Historical configurations and completed predictions remain untouched.
        from zevo.engine.run.inference_alignment import align_reused_config
        previous_execution = await _latest_slurm_resource_request(session, ticket)
        allow_alignment = previous_execution is None
        if inference_config_path:
            inference_config_path = align_reused_config(
                inference_config_path, shared_core, work_dir, allow_create=allow_alignment)
        for member in suite_members:
            if member.inference_config_path:
                member.inference_config_path = align_reused_config(
                    member.inference_config_path, shared_core, work_dir, allow_create=allow_alignment)
        core_file = Path(work_dir) / "shared_inference_core.json"
        core_file.parent.mkdir(parents=True, exist_ok=True)
        core_file.write_text(json.dumps(shared_core, indent=2), encoding="utf-8")
    primary_index = next((
        index for index, item in enumerate(frozen_suite)
        if str(item.get("name") or "") == primary_name
    ), 0)
    slurm_job = await _slurm_stage_job_contract(
        run=run, ticket=ticket, work_dir=work_dir, filename="predict.sbatch",
        device_info_path=device_info_path, session=session, stage="inference",
        inference_config_path=inference_config_path,
    )
    return InferenceTaskInput(
        ticket_id=ticket.id,
        **_customization_kwargs(ticket.customization or {}),
        run_context=dict(specialist_context or {}),
        operation="run_inference",
        run_id=str(ticket.run_id or ""),
        iteration=int(ticket.iteration or 0),
        benchmark_id=(
            benchmark_member_id(
                "test" if ticket.lane == "held_out_test" else "validation",
                primary_index,
            ) if frozen_suite else ""
        ),
        test_set_name=str(payload.get("test_set_name") or ""),
        model_source=str(payload.get("model_source") or "base_model"),
        configuration_mode=(
            "reuse" if inference_config_path else "select"
        ),
        scoring_set=scoring_set,
        sample_submission=submission,
        checkpoint_path=(
            input_path(inputs, "checkpoint")
            if payload.get("model_source") == "checkpoint" else ""
        ),
        base_model=_require(payload, "base_model", ticket),
        branch_transition=dict(payload.get("branch_transition") or {}),
        inference_data_profile_path=input_path(
            inputs, "inference_data_profile", required=False,
        ),
        inference_config_path=inference_config_path,
        shared_inference_core=shared_core,
        inference_config_schema=InferenceRunConfig.model_json_schema(),
        inference_mapping_contract=inference_mapping_contract(),
        config_validation_command=(
            "python -m zevo.contracts.configuration validate inference "
            "<absolute-yaml-path>"
            + (
                " --adaptive-vllm-memory"
                if generation_backend == "vllm" else ""
            )
            + (f" --shared-core {shlex.quote(str(core_file))}" if shared_core else "")
        ),
        memory_helper_path=(
            str(Path(work_dir) / "zevo_inference_memory.py")
            if generation_backend == "vllm" else ""
        ),
        length_calibration_helper_path=(
            str(Path(work_dir) / "zevo_length_calibration.py")
            if not inference_config_path else ""
        ),
        gpu_runtime_helper_path=str(Path(work_dir) / "zevo_gpu_runtime.py"),
        parallel_runner_path=str(Path(work_dir) / "zevo_parallel_inference.py"),
        remote_env_helper_path=(
            str(Path(work_dir) / "zevo_remote_env.sh")
            if str(run.gpu_provider or "instance") != "cluster" else ""
        ),
        recommended_gpus_per_replica=max(1, slurm_job.estimated_gpus),
        parallel_workload_rows=sum(
            max(0, int(item.get("n_rows") or 0))
            for item in (
                _heldout_test_sets(run) if ticket.lane == "held_out_test"
                else _validation_sets(run)
            )
        ),
        predictions_validation_command=(
            "python -m zevo.engine.artifact_validation validate-predictions "
            "--predictions <absolute-predictions-csv-path> "
            f"--questions {shlex.quote(scoring_set)} "
            f"--sample-submission {shlex.quote(submission)}"
        ),
        reusable_predict_script_path=input_path(
            inputs, "predict_script", required=False,
        ),
        option_scoring_helper_path=str(
            Path(work_dir) / "zevo_option_scoring.py"
        ),
        configuration_suggestions=dict(payload.get("configuration_suggestions") or {}),
        configuration_pins=dict(payload.get("configuration_pins") or {}),
        device_info_path=device_info_path,
        slurm_job=slurm_job,
        work_dir=work_dir,
        primary_member_work_dir=str(Path(work_dir) / "suite" / "000"),
        generation_backend=generation_backend,
        suite_members=suite_members,
    )


async def _build_evaluation_suite_members(
    ticket: Ticket, payload: dict, inputs: dict, run: Run,
    session: AsyncSession,
) -> list[EvaluationSuiteMemberInput]:
    suite = (
        _heldout_test_sets(run)
        if ticket.lane == "held_out_test" else _validation_sets(run)
    )
    primary_name = str((payload.get("test_set_name") or ""))
    if ticket.lane != "held_out_test":
        primary_name = _validation_member_name(ticket) or (
            str(suite[0].get("name") or "Validation") if suite else ""
        )
    pred_binding = dict(inputs.get("predictions") or {})
    source_id = str(pred_binding.get("source_ticket_id") or "")
    members: list[EvaluationSuiteMemberInput] = []
    if len(suite) > 1 and source_id:
        from zevo.engine.run.remeasurement import evaluation_prediction
        if ticket.lane == "held_out_test":
            from zevo.holdout_storage import resolve_asset
        for index, item in enumerate(suite):
            name = str(item.get("name") or "")
            from zevo.engine.run.remeasurement import replay_item, retained_scores
            if name == primary_name or name in retained_scores(replay_item(run, ticket.id)):
                continue
            product = await evaluation_prediction(session, run, ticket, name, inputs=inputs)
            if product is None:
                raise ValueError(f"Evaluation suite has no predictions for {name!r}")
            member_scoring = str(item.get(
                "test_set" if ticket.lane == "held_out_test" else "validation_set"
            ) or "")
            member_script = str(item.get("evaluation_script") or "")
            member_submission = str(item.get("sample_submission") or "")
            if ticket.lane == "held_out_test":
                member_scoring = resolve_asset(member_scoring)
                member_script = resolve_asset(member_script) if member_script else ""
                member_submission = resolve_asset(member_submission)
            members.append(EvaluationSuiteMemberInput(
                name=name,
                benchmark_id=benchmark_member_id(
                    "test" if ticket.lane == "held_out_test" else "validation",
                    index,
                ),
                predictions_path=product.path,
                scoring_set=member_scoring,
                sample_submission=member_submission,
                metric=str(item.get("metric") or ""),
                evaluation_script=member_script,
                evaluator_sha256=str(item.get("evaluator_sha256") or ""),
                answer_fields=list(item.get("answer_fields") or []),
                evaluation_config=({"prediction_column": item["prediction_column"]}
                                   if item.get("prediction_column") else {}),
                code_execution_adapter=str(item.get("code_execution_adapter") or ""),
            ))
    return members


def _build_evaluation_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str, run: Run,
    *, suite_members: list[EvaluationSuiteMemberInput] | None = None,
) -> EvaluationTaskInput:
    # Each member is scored with its own frozen full set, evaluator and schema.
    del work_dir
    if ticket.customization:
        raise ValueError(
            "Evaluation is a deterministic system stage and cannot carry "
            "Agent customization"
        )
    suite = (
        _heldout_test_sets(run)
        if ticket.lane == "held_out_test" else _validation_sets(run)
    )
    primary_name = str(payload.get("test_set_name") or "")
    if ticket.lane != "held_out_test":
        primary_name = _validation_member_name(ticket) or (
            str(suite[0].get("name") or "Validation") if suite else ""
        )
    primary_index = next((
        index for index, item in enumerate(suite)
        if str(item.get("name") or "") == primary_name
    ), 0)
    return EvaluationTaskInput(
        ticket_id=ticket.id,
        **_customization_kwargs(ticket.customization or {}),
        predictions_path=input_path(inputs, "predictions"),
        test_set_name=primary_name,
        benchmark_id=(
            benchmark_member_id(
                "test" if ticket.lane == "held_out_test" else "validation",
                primary_index,
            ) if suite else ""
        ),
        code_execution_adapter=str(payload.get("code_execution_adapter") or ""),
        scoring_set=_eval_set_of(payload, ticket),
        evaluation_script=str(payload.get("evaluation_script") or ""),
        evaluator_sha256=str(payload.get("evaluator_sha256") or ""),
        sample_submission=str(payload.get("sample_submission") or ""),
        answer_fields=list(payload.get("answer_fields") or []),
        # Task-owned metric, stamped on every evaluation invocation. The script
        # emits this metric's stable top-level `score`, or the built-in scorer
        # computes the named metric when no script is supplied.
        metric=_require(payload, "metric", ticket),
        evaluation_config=dict(payload.get("evaluation_config") or {}),
        suite_members=list(suite_members or []),
    )


def _build_registry_input(
    ticket: Ticket, payload: dict, inputs: dict, work_dir: str
) -> RegisterTaskInput:
    device_info_path = input_path(inputs, "device_info", required=False)
    expected_version_tag = model_tag_for_run(str(ticket.run_id or ""))
    return RegisterTaskInput(
        ticket_id=ticket.id,
        run_id=str(ticket.run_id or ""),
        iteration=int(ticket.iteration or 0),
        expected_version_tag=expected_version_tag,
        registry_entry_schema=RegistryEntry.model_json_schema(),
        registry_validation_command=(
            "python -m zevo.contracts.model_registry validate-entry "
            "<absolute-registry-yaml-path> --run-id "
            f"{shlex.quote(str(ticket.run_id or ''))} --version-tag "
            f"{shlex.quote(expected_version_tag)}"
        ),
        **_customization_kwargs(ticket.customization or {}),
        checkpoint_path=input_path(inputs, "checkpoint"),
        train_config_path=input_path(inputs, "train_config"),
        checkpoint_is_remote=bool(payload.get("checkpoint_is_remote", False)),
        metrics_path=input_path(inputs, "metrics"),
        device_info_path=device_info_path,
        base_model=_require(payload, "base_model", ticket),
        training_method=_require(payload, "training_method", ticket),
        # Registry writes a host-visible YAML snapshot. Resolve the display form
        # here so the specialist can copy this provenance verbatim instead of
        # having to guess which input paths need /app stripped.
        dataset_source=host_path(str(payload.get("dataset_source") or "")),
        task_objective=_require(payload, "task_objective", ticket),
        metric=_require(payload, "metric", ticket),
        metric_direction=_require(payload, "metric_direction", ticket),
        registry_path=str(Path(work_dir) / "registry.yaml"),
        work_dir=work_dir,
    )


def _build_orchestrate_input(ticket: Ticket, payload: dict) -> OrchestratorTaskInput:
    user_request = dict(payload.get("user_request") or {})
    # Enforce the boundary at invocation time too, so an already-created Run
    # whose supervisor payload predates the isolation change cannot keep seeing
    # Validation on later wakeups.
    for key, empty in (
        ("validation_set", ""),
        ("validation_answer_fields", []),
        ("validation_sample_submission", ""),
        ("validation_evaluation_script", ""),
        ("validation_evaluator_sha256", ""),
    ):
        user_request[key] = empty
    return OrchestratorTaskInput(
        ticket_id=ticket.id,
        iteration=int(ticket.iteration or 0),
        trigger=payload.get("trigger") or {},
        task_objective=str(payload.get("task_objective") or ""),
        agent_objective=str(payload.get("agent_objective") or ""),
        user_request=user_request,
        history=payload.get("history") or [],
        run_id=ticket.run_id,
        supervisor_ticket_id=ticket.id,
        ticket_creation_schema=CreateTicketBody.model_json_schema(),
        ticket_record_schema=CreateTicketResponse.model_json_schema(),
        ticket_creation_response_id_command=(
            "python -m zevo.contracts.tickets created-ticket-id"
        ),
        specialist_request_payload_schemas=specialist_request_payload_schemas(),
        specialist_stored_payload_schemas=specialist_stored_payload_schemas(),
        specialist_input_binding_contracts=specialist_input_binding_contracts(),
        artifact_binding_schema=ArtifactBinding.model_json_schema(),
        run_patch_schema=PatchRunRequest.model_json_schema(),
        mode=payload["mode"],
        customizations=payload.get("customizations") or {},
        validation_rows=int(payload.get("validation_rows", 0) or 0),
        budget=payload.get("budget") or {},
        dataset_profile=payload.get("dataset_profile") or {},
        runtime=payload["runtime"],
    )


async def _run_instruction_context(
    session: AsyncSession, *, run: Run, ticket: Ticket,
) -> list[dict[str, str]]:
    """Deliver durable, unresolved Run requests to the responsible agent."""
    receives = (
        ticket.id == run.supervisor_ticket_id
        or (not run.supervisor_ticket_id and run.mode == "single_stage")
    )
    if not receives:
        return []
    rows = (await session.execute(
        select(RunInstruction)
        .where(
            RunInstruction.run_id == run.id,
            RunInstruction.status.in_(
                ("queued", "delivered", "scheduled", "needs_input")
            ),
        )
        .order_by(RunInstruction.created_at, RunInstruction.id)
    )).scalars().all()
    context = []
    changed = False
    for row in rows:
        context.append({
            "kind": "run_instruction",
            "id": row.id,
            "run_id": run.id,
            "source_ticket_id": row.source_ticket_id or "",
            "status": row.status,
            "body": row.body[:4000],
            "agent_response": (row.agent_response or "")[:4000],
        })
        if row.status == "queued":
            row.status = "delivered"
            row.updated_at = datetime.now(timezone.utc)
            changed = True
    if changed:
        await session.commit()
    return context


def _build_freeform_input(
    *, agent_id: str, ticket: Ticket, payload: dict, work_dir: str
) -> FreeformInput:
    attachments = payload.get("attachments") or []
    if not isinstance(attachments, list):
        attachments = [str(attachments)]
    return FreeformInput(
        ticket_id=ticket.id,
        agent_id=agent_id,
        request=str(payload.get("request") or ""),
        attachments=[str(a) for a in attachments],
        work_dir=work_dir,
        run_id=ticket.run_id or "",
    )


def _stage_gpu_runtime_helper(inp: BaseModel, work_dir: str) -> BaseModel:
    """Expose the GPU capability to every typed specialist, including new stages."""
    from zevo.contracts._base import AgentTaskInput
    if not isinstance(inp, AgentTaskInput):
        return inp
    helper_path = Path(work_dir) / "zevo_gpu_runtime.py"
    shutil.copyfile(REPO_ROOT / "playbook/runners/gpu_runtime.py", helper_path)
    resume_path = Path(work_dir) / "zevo_stage_resume.py"
    shutil.copyfile(REPO_ROOT / "playbook/runners/stage_resume.py", resume_path)
    return inp.model_copy(update={"gpu_runtime_helper_path": str(helper_path),
                                  "stage_resume_helper_path": str(resume_path)})


async def _bind_evaluation_compute(session, run, ticket, inputs, work_dir, inp):
    """Inherit the inference's exact compute route, including legacy tickets."""
    binding = dict(inputs.get("device_info") or {})
    if not binding:
        source_id = str((inputs.get("predictions") or {}).get("source_ticket_id") or "")
        source = await session.get(Ticket, source_id) if source_id else None
        if source is None or source.run_id != run.id:
            raise ValueError("Evaluation requires predictions from this Run's compute stage")
        binding = dict((source.inputs or {}).get("device_info") or {})
    if not binding:
        raise ValueError("Evaluation has no compute route; provision resources before scoring")
    from zevo.engine.run.resource_recovery import current_device_binding
    binding = (await current_device_binding(session, run, {"device_info": binding}))["device_info"]
    resolved = await resolve_input_bindings(session, run_id=run.id, inputs={"device_info": binding})
    path = input_path(resolved, "device_info")
    info = InfrastructureDeviceInfo.model_validate_json(Path(path).read_text())
    if info.run_id != run.id:
        raise ValueError("Evaluation device belongs to another Run")
    ticket.inputs = {**dict(ticket.inputs or {}), "device_info": resolved["device_info"]}
    contract = await _slurm_stage_job_contract(run=run, ticket=ticket, work_dir=work_dir,
        filename="evaluate.sbatch", device_info_path=path, session=session, stage="evaluation")
    route = info.cluster or info.instance
    # Stable directory: completed benchmark receipts survive Slurm attempts.
    remote = str(PurePosixPath(route.workdir) / ticket.id / "evaluation")
    return inp.model_copy(update={"device_info_path": path, "slurm_job": contract,
                                  "remote_work_dir": remote})


async def _build_input(
    *, agent_id: str, ticket: Ticket, payload: dict, inputs: dict,
    work_dir: str,
    generation_backend: str, run: Run, session: AsyncSession,
    specialist_context: dict | None = None,
    activation_payload: dict | None = None,
    activation_source: str = "",
    activation_reason: str = "",
) -> BaseModel:
    # Freeform tickets (a direct user call) bypass the per-agent typed
    # builders -- a single FreeformInput is built and passed through. The agent's
    # ## FREEFORM MODE doc section tells it how to interpret the NL request.
    if ticket.input_format == "freeform":
        return _build_freeform_input(
            agent_id=agent_id, ticket=ticket, payload=payload, work_dir=work_dir
        )
    if agent_id == "orchestrator":
        from zevo.engine.run.cloud_recovery import recovery_context
        from zevo.engine.run.supervisor import supervisor_activation_payload
        payload = supervisor_activation_payload(run, payload, activation_payload,
            source=activation_source, reason=activation_reason)
        payload = {**payload, "runtime": {**payload["runtime"],
            "cloud_resource_recoveries": await recovery_context(session, run),
            "adaptive_mid_training_evaluation": bool((run.lifecycle or {}).get("adaptive_mid_training_evaluation")),
            "validation_generation_reports": validation_generation_reports(run),
            "adaptive_checkpoints": checkpoint_orchestration_context(run),
            "adaptive_training_requests": list((run.lifecycle or {}).get("adaptive_training_requests", {}).values())}}
        return _build_orchestrate_input(ticket, payload)
    if agent_id == "data":
        data_input = _build_data_input(
            ticket, payload, inputs, work_dir, run, specialist_context,
        )
        if (
            isinstance(data_input, DataTaskInput)
            and data_input.device_info_path
            and data_input.operation == "prepare_run_data"
        ):
            data_input = data_input.model_copy(update={
                "slurm_job": await _slurm_stage_job_contract(
                    run=run,
                    ticket=ticket,
                    work_dir=work_dir,
                    filename="data.sbatch",
                    device_info_path=data_input.device_info_path,
                    session=session,
                    stage="data",
                ),
            })
        return data_input
    if agent_id == "infrastructure":
        return await _build_infra_input(
            ticket, payload, inputs, work_dir, run, session, specialist_context,
        )
    if agent_id == "train":
        return await _build_train_input(
            ticket, payload, inputs, work_dir, generation_backend, run,
            session, specialist_context,
        )
    if agent_id == "inference":
        from zevo.engine.run.adaptive_training import is_checkpoint_stage, build_checkpoint_inference_input
        if is_checkpoint_stage(ticket):
            return await build_checkpoint_inference_input(session, run, ticket, work_dir, generation_backend, specialist_context)
        return await _build_inference_input(
            ticket, payload, inputs, work_dir, generation_backend, run,
            session, specialist_context,
        )
    if agent_id == "evaluation":
        from zevo.engine.run.adaptive_training import is_checkpoint_evaluation, build_checkpoint_evaluation_input
        if is_checkpoint_evaluation(ticket):
            evaluation_input = await build_checkpoint_evaluation_input(session, run, ticket, work_dir)
        else:
            evaluation_input = _build_evaluation_input(
                ticket, payload, inputs, work_dir, run,
                suite_members=await _build_evaluation_suite_members(
                    ticket, payload, inputs, run, session,
                ),
            )
        return await _bind_evaluation_compute(session, run, ticket, inputs, work_dir, evaluation_input)
    if agent_id == "registry":
        registry_input = _build_registry_input(ticket, payload, inputs, work_dir)
        registry_input.model_save_policy = dict((run.lifecycle or {}).get("model_save_policy") or {})
        if registry_input.model_save_policy:
            from zevo.contracts.model_save import ModelSavePolicy
            from zevo.engine.run.model_save import save_identity
            receipt = (run.lifecycle or {}).get("model_storage") or {}
            identity = save_identity(run, registry_input.checkpoint_path,
                                     ModelSavePolicy.model_validate(registry_input.model_save_policy))
            if receipt.get("identity") == identity and receipt.get("ticket_id", ticket.id) == ticket.id:
                registry_input.saved_model_path = receipt["path"]
                registry_input.saved_model_revision = receipt["revision"]
        if registry_input.device_info_path:
            registry_input.slurm_job = await _slurm_stage_job_contract(
                run=run, ticket=ticket, work_dir=work_dir, filename="registry.sbatch",
                device_info_path=registry_input.device_info_path, session=session, stage="registry")
        return registry_input
    raise ValueError(f"no input builder for agent_id={agent_id!r}")


def _resolve_heldout_payload_assets(ticket: Ticket, payload: dict) -> dict:
    """Resolve logical Test paths only at held-out execution time.

    Ticket creation may run in the optimization scheduler, which deliberately
    has no private holdout mount. Resolving there stamps an unreadable logical
    path into the work order. The held-out scheduler owns the mount, so it
    resolves a transient payload copy immediately before building Agent input;
    the private physical path is never persisted back to the Ticket.
    """
    resolved = dict(payload or {})
    if ticket.lane != "held_out_test":
        return resolved

    from zevo.holdout_storage import resolve_asset

    for key in ("scoring_set", "sample_submission", "evaluation_script"):
        value = str(resolved.get(key) or "").strip()
        if value:
            resolved[key] = resolve_asset(value)
    return resolved


async def _build_specialist_context(
    session: AsyncSession, *, run: Run, ticket: Ticket, payload: dict,
) -> dict:
    """Build engine-owned evidence without turning suggestions into commands."""

    if ticket.lane == "held_out_test":
        return {}

    supervisor = (await session.execute(select(Ticket).where(
        Ticket.run_id == run.id,
        Ticket.agent_id == "orchestrator",
    ).limit(1))).scalar_one_or_none()
    supervisor_payload = dict(supervisor.payload or {}) if supervisor else {}
    user_request = dict(supervisor_payload.get("user_request") or {})
    for key in (
        "test_set", "test_answer_fields", "test_sample_submission",
        "evaluation_script", "evaluator_sha256",
    ):
        user_request.pop(key, None)
    if ticket.agent_id == "inference":
        for key in (
            "validation_set", "validation_answer_fields",
            "validation_sample_submission",
        ):
            user_request.pop(key, None)

    previous_iteration = max(0, int(ticket.iteration or 0) - 1)
    prior_outputs: dict[str, dict] = {}
    if int(ticket.iteration or 0) > 0:
        rows = (await session.execute(
            select(Ticket.agent_id, HeartbeatResult.output)
            .join(HeartbeatResult, HeartbeatResult.ticket_id == Ticket.id)
            .where(
                Ticket.run_id == run.id,
                Ticket.iteration == previous_iteration,
                Ticket.lane == "optimization",
                Ticket.agent_id.in_(("train", "evaluation")),
                ~Ticket.id.startswith("mid-eval-"), ~Ticket.id.startswith("mid-infer-"),
                HeartbeatResult.status.in_(("succeeded", "degraded")),
            )
            .order_by(HeartbeatResult.created_at.desc())
        )).all()
        for agent_id, output in rows:
            prior_outputs.setdefault(str(agent_id), dict(output or {}))

    from zevo.engine.cost.budget import snapshot_for_run
    budget = await snapshot_for_run(session, run.id)
    validation_history = list(run.history or [])
    # An auto Run has no metric until its scoping Ticket derives one; showing
    # the column default here would read as a decision already made.
    scoring_pending = not bool(getattr(run, "scoring_settled", True))
    from zevo.engine.run.gpu_controller import is_continuous_optimization
    context: dict = {
        "task_objective": run.task_objective,
        "agent_objective": run.agent_objective,
        "metric": "" if scoring_pending else run.validation_metric,
        "metric_direction": "" if scoring_pending else run.validation_metric_direction,
        "dataset_profile": dict(supervisor_payload.get("dataset_profile") or {}),
        "prior_train_result": prior_outputs.get("train", {}),
        "prior_validation_result": prior_outputs.get("evaluation", {}),
        "validation_history": validation_history,
        "validation_generation_reports": validation_generation_reports(run),
        "used_training_methods": [
            str(row.get("training_method"))
            for row in validation_history
            if isinstance(row, dict) and str(row.get("training_method") or "")
        ],
        "runtime": {
            "gpu_provider": run.gpu_provider,
            "gpu_allocation_mode": getattr(run, "gpu_allocation_mode", None) or "per_stage",
            "num_gpus": run.num_gpus,
            "generation_backend": run.generation_backend,
            "adaptive_mid_training_evaluation": bool((run.lifecycle or {}).get("adaptive_mid_training_evaluation")),
            "max_queue_wait_hours": float(run.max_queue_wait_hours or 0.0),
        },
        "budget": {
            "max_cost_usd": budget.max_cost_usd,
            "spent_usd": budget.spent_usd,
            "remaining_usd": budget.remaining_usd,
            "projected_next_iteration_usd": budget.projected_next_iteration_usd,
            "can_afford_next_iteration": budget.can_afford_next_iteration,
            "projection_basis": budget.projection_basis,
            "max_runtime_hours": budget.max_runtime_hours,
            "max_queue_wait_hours": budget.max_queue_wait_hours,
            "queue_wait_hours": budget.queue_wait_hours,
            "elapsed_runtime_hours": budget.elapsed_runtime_hours,
            "remaining_runtime_hours": budget.remaining_runtime_hours,
            "over_time_limit": budget.over_time_limit,
            "projected_next_iteration_hours": budget.projected_next_iteration_hours,
            "can_finish_next_iteration_in_time": budget.can_finish_next_iteration_in_time,
            "runtime_projection_basis": budget.runtime_projection_basis,
        },
        "iteration_horizon": {
            "continuous_optimization": is_continuous_optimization(run),
            "budget": int(run.iteration_budget or 0),
            "completed": int(run.iterations_completed or 0),
            "remaining": max(
                0,
                int(run.iteration_budget or 0) - int(run.iterations_completed or 0),
            ) if int(run.iteration_budget or 0) > 0 else 0,
        },
    }
    if ticket.agent_id == "data":
        # The cached dataset profile can include scoring-set-derived task-shape
        # hints in older Runs. Data may use scalar evaluation outcomes to judge
        # whether a completed training experiment helped, but it must select
        # and transform training sources without Validation content/statistics.
        context.pop("dataset_profile", None)
        prior_validation = dict(context.get("prior_validation_result") or {})
        context["prior_validation_result"] = {
            key: value for key, value in prior_validation.items()
            if key in {"status", "metric", "score", "metrics", "summary"}
        }
    # Infrastructure needs model/data scale as advisory capacity evidence. For
    # every execution Specialist, the complete stored payload is the sole
    # authority; repeating user pins in run_context would create a hidden
    # second configuration source.
    if ticket.agent_id == "infrastructure":
        context["user_request"] = user_request
        context["decision_pins"] = dict(run.decision_pins or {})
    return context


def _artifact_binding(role: str, source: Ticket) -> dict[str, str]:
    return {"artifact_role": role, "source_ticket_id": source.id}


def _finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _training_diagnostics_from_events(events: list[Any]) -> TrainingDiagnostics:
    """Summarize the newest concrete Trainer attempt without Agent inference."""

    progress: list[dict[str, Any]] = []
    for event in events:
        if isinstance(event, dict):
            row = event
        else:
            row = {
                "attempt_id": getattr(event, "attempt_id", ""),
                "event_type": getattr(event, "event_type", ""),
                "phase": getattr(event, "phase", ""),
                "current_step": getattr(event, "current_step", 0),
                "total_steps": getattr(event, "total_steps", 0),
                "loss": getattr(event, "loss", -1.0),
                "extras": getattr(event, "extras", {}) or {},
                "ts": getattr(event, "ts", None),
            }
        if str(row.get("event_type") or "") == "progress":
            progress.append(row)
    if not progress:
        return TrainingDiagnostics()

    # Marker ingestion preserves process order even when a remote clock is
    # unavailable and several swept rows receive nearly identical timestamps.
    # The last observed progress row therefore identifies the newest attempt
    # more reliably than comparing clocks across machines.
    newest = progress[-1]
    attempt_id = str(newest.get("attempt_id") or "")
    selected = sorted(
        [row for row in progress if str(row.get("attempt_id") or "") == attempt_id],
        key=lambda row: (int(row.get("current_step") or 0), str(row.get("ts") or "")),
    )
    # One remote marker may be observed live by the Slurm watcher and then
    # replayed when Collect reads the completed log. Collapse both copies by
    # Trainer step. Training and evaluation records at the same step enrich the
    # same row rather than counting as two measurements.
    by_step: dict[int, dict[str, float | None]] = {}
    for row in selected:
        step = max(0, int(row.get("current_step") or 0))
        extras = dict(row.get("extras") or {})
        validation = next((
            value for key in ("eval_loss", "validation_loss", "val_loss")
            if (value := _finite_number(extras.get(key))) is not None
        ), None)
        # Prefer the per-step loss. `train_loss` on Trainer's terminal summary
        # is a whole-run aggregate and must not replace the final curve point.
        training = _finite_number(extras.get("loss"))
        is_terminal_summary = any(
            key in extras for key in (
                "train_runtime", "total_flos",
                "train_samples_per_second", "train_steps_per_second",
            )
        )
        if training is None and not is_terminal_summary:
            training = _finite_number(extras.get("train_loss"))
        if training is None and validation is None and not is_terminal_summary:
            value = _finite_number(row.get("loss"))
            if value is not None and value >= 0:
                training = value
        point = by_step.setdefault(step, {"training": None, "validation": None})
        if training is not None and training >= 0:
            point["training"] = training
        if validation is not None and validation >= 0:
            point["validation"] = validation

    training_points = [
        (step, float(point["training"]))
        for step, point in sorted(by_step.items())
        if point["training"] is not None
    ]
    validation_points = [
        (step, float(point["validation"]))
        for step, point in sorted(by_step.items())
        if point["validation"] is not None
    ]

    def summarize(points: list[tuple[int, float]]) -> LossSeriesSummary:
        if not points:
            return LossSeriesSummary()
        minimum_step, minimum = min(points, key=lambda point: point[1])
        return LossSeriesSummary(
            points=len(points),
            first=points[0][1],
            final=points[-1][1],
            minimum=minimum,
            minimum_step=minimum_step,
        )

    train_summary = summarize(training_points)
    validation_summary = summarize(validation_points)
    observations: list[str] = []
    if train_summary.points >= 2 and train_summary.first is not None:
        if train_summary.final < train_summary.first:
            observations.append("training_loss_decreased")
        elif train_summary.final > train_summary.first:
            observations.append("training_loss_increased")
    if validation_summary.points >= 2 and validation_summary.first is not None:
        if validation_summary.final < validation_summary.first:
            observations.append("validation_loss_decreased")
        elif validation_summary.final > validation_summary.first:
            observations.append("validation_loss_increased")
        if (
            validation_summary.minimum is not None
            and validation_summary.final is not None
            and validation_summary.final > validation_summary.minimum
            and validation_summary.minimum_step != validation_points[-1][0]
        ):
            observations.append("validation_loss_rose_after_minimum")
    return TrainingDiagnostics(
        attempt_id=attempt_id,
        final_step=max((int(row.get("current_step") or 0) for row in selected), default=0),
        total_steps=max((int(row.get("total_steps") or 0) for row in selected), default=0),
        training_loss=train_summary,
        validation_loss=validation_summary,
        observations=observations,
    )


def _validate_specialist_yaml(
    result: BaseModel, inp: BaseModel, *, advisory_warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Validate durable YAML, separating experiment invariants from metadata.

    Prompt/measurement reuse, lineage, user pins, and realized method semantics
    are hard constraints. Explanation and method-branch-label drift is advisory: it
    remains visible without invalidating an otherwise reproducible experiment.
    """
    warnings = advisory_warnings if advisory_warnings is not None else []
    from zevo.contracts.configuration import inference_execution_contract

    def assigned(value: object) -> bool:
        return value not in (None, "", 0, {}, [])

    def require_suggestion_decisions(config: Any, suggestions: dict[str, Any]) -> None:
        expected = {key for key, value in suggestions.items() if assigned(value)}
        reported = {decision.key for decision in config.suggestion_decisions}
        missing = sorted(expected - reported)
        if missing:
            warnings.append(
                "configuration YAML does not record decisions for suggestions: "
                + ", ".join(missing)
            )

    if isinstance(result, InferenceResult) and result.status == "succeeded":
        if not Path(result.inference_config_path).is_absolute():
            raise ValueError("inference_config_path must be absolute")
        config = load_inference_config(result.inference_config_path)
        if not isinstance(inp, InferenceTaskInput):
            raise ValueError("InferenceResult received a non-Inference input")
        validate_inference_core(config, inp.shared_inference_core)
        diagnostics = load_generation_diagnostics(
            result.generation_diagnostics_path
        )
        if len(diagnostics.records) != result.n_requests:
            raise ValueError(
                "generation diagnostics row count differs from "
                "InferenceResult.n_requests"
            )
        if "--adaptive-vllm-memory" in inp.config_validation_command:
            validate_adaptive_vllm_memory_config(config)
        if config.base_model != inp.base_model:
            raise ValueError("inference_config.yaml base_model differs from Ticket input")
        if config.generation_backend != inp.generation_backend:
            raise ValueError(
                "inference_config.yaml generation_backend differs from Run runtime"
            )
        pins = dict(inp.configuration_pins or {})
        for key in ("prompt_framing", "system_prompt"):
            if key in pins and getattr(config.prompt, key) != pins[key]:
                raise ValueError(f"inference_config.yaml violates pinned {key}")
        for key, value in dict(pins.get("inference_config") or {}).items():
            if config.measurement.inference_config.get(key) != value:
                raise ValueError(
                    f"inference_config.yaml violates pinned inference_config.{key}"
                )
        for key, value in dict(pins.get("decoding_config") or {}).items():
            if getattr(config.measurement, key) != value:
                raise ValueError(
                    f"inference_config.yaml violates pinned decoding_config.{key}"
                )
        if (
            inp.length_calibration_helper_path
            and inp.configuration_mode == "select"
            and config.measurement.inference_config.get("scoring_mode", "generate") == "generate"
        ):
            validate_length_calibration(result.inference_config_path, inp.scoring_set)
        require_suggestion_decisions(config, inp.configuration_suggestions)
        if inp.inference_config_path:
            supplied = load_inference_config(inp.inference_config_path)
            if inference_execution_contract(config) != inference_execution_contract(supplied):
                raise ValueError(
                    "trained-model inference changed baseline inference_config.yaml"
                )
        if (
            inp.reusable_predict_script_path
            and not _same_local_file(
                result.predict_script_path, inp.reusable_predict_script_path,
            )
            and not result.notes.strip()
        ):
            warnings.append(
                "Inference regenerated predict.py without documenting the concrete "
                "incompatibility that prevented reuse"
            )
        if "--adaptive-vllm-memory" in inp.config_validation_command:
            problem = _python_memory_helper_problem(result.predict_script_path)
            if problem:
                raise ValueError(problem)
        expected_members = {member.name: member for member in inp.suite_members}
        result_members = {member.name: member for member in result.suite_members}
        if set(result_members) != set(expected_members):
            raise ValueError(
                "inference suite results differ from assigned members: "
                f"expected {sorted(expected_members)}, got {sorted(result_members)}"
            )
        shared_runtime = {
            "base_model": config.base_model,
            "generation_backend": config.generation_backend,
            "tokenizer_source": config.tokenizer_source,
            "chat_template_source": config.chat_template_source,
            "chat_template_hash": config.chat_template_hash,
            "llm_kwargs": dict(config.implementation_config or {}).get("llm_kwargs"),
        }
        for name, member_result in result_members.items():
            member = expected_members[name]
            if member_result.test_set_name != member.test_set_name:
                raise ValueError(
                    f"suite member {name!r} changed its test_set_name"
                )
            if not Path(member_result.inference_config_path).is_absolute():
                raise ValueError(
                    f"suite member {name!r} inference_config_path must be absolute"
                )
            member_config = load_inference_config(
                member_result.inference_config_path
            )
            validate_inference_core(member_config, inp.shared_inference_core or inference_core(config))
            member_diagnostics = load_generation_diagnostics(
                member_result.generation_diagnostics_path
            )
            if len(member_diagnostics.records) != member_result.n_requests:
                raise ValueError(
                    f"suite member {name!r} diagnostics count differs from n_requests"
                )
            if "--adaptive-vllm-memory" in inp.config_validation_command:
                validate_adaptive_vllm_memory_config(member_config)
            if (
                inp.length_calibration_helper_path
                and member.configuration_mode == "select"
                and member_config.measurement.inference_config.get("scoring_mode", "generate") == "generate"
            ):
                validate_length_calibration(
                    member_result.inference_config_path, member.scoring_set,
                )
            member_runtime = {
                "base_model": member_config.base_model,
                "generation_backend": member_config.generation_backend,
                "tokenizer_source": member_config.tokenizer_source,
                "chat_template_source": member_config.chat_template_source,
                "chat_template_hash": member_config.chat_template_hash,
                "llm_kwargs": dict(member_config.implementation_config or {}).get(
                    "llm_kwargs"
                ),
            }
            if member_runtime != shared_runtime:
                raise ValueError(
                    f"suite member {name!r} changed the shared model runtime; "
                    "all inference replicas must use the same model configuration"
                )
            member_pins = dict(member.configuration_pins or {})
            for key in ("prompt_framing", "system_prompt"):
                if key in member_pins and getattr(
                    member_config.prompt, key
                ) != member_pins[key]:
                    raise ValueError(
                        f"suite member {name!r} violates pinned {key}"
                    )
            for key, value in dict(
                member_pins.get("inference_config") or {}
            ).items():
                if member_config.measurement.inference_config.get(key) != value:
                    raise ValueError(
                        f"suite member {name!r} violates pinned "
                        f"inference_config.{key}"
                    )
            for key, value in dict(
                member_pins.get("decoding_config") or {}
            ).items():
                if getattr(member_config.measurement, key) != value:
                    raise ValueError(
                        f"suite member {name!r} violates pinned decoding_config.{key}"
                    )
            if member.inference_config_path:
                supplied = load_inference_config(member.inference_config_path)
                if inference_execution_contract(member_config) != inference_execution_contract(supplied):
                    raise ValueError(
                        f"suite member {name!r} must reuse its baseline execution config"
                    )
        return config.model_dump(mode="json")

    if isinstance(result, TrainResult) and result.status in {"succeeded", "deferred"}:
        if not Path(result.train_config_path).is_absolute():
            raise ValueError("train_config_path must be absolute")
        config = load_train_config(result.train_config_path)
        if not isinstance(inp, TrainTaskInput):
            raise ValueError("TrainResult received a non-Train input")
        if result.tracking_url != inp.execution_contract.tracking_url:
            raise ValueError(
                "TrainResult.tracking_url must exactly match the engine-owned "
                "Weights & Biases URL (or remain empty when tracking is disabled)"
            )
        if inp.slurm_job.enabled and inp.slurm_job.transport == "slurm":
            validate_cluster_train_config(config)
        inference = load_inference_config(inp.inference_config_path)
        if config.iteration != inp.iteration:
            raise ValueError("train_config.yaml iteration differs from Ticket iteration")
        if config.training.data_selection.source_rows != inp.dataset_rows:
            raise ValueError(
                "train_config.yaml data_selection.source_rows differs from "
                "the bound prepared Training row count"
            )
        if config.data_signature != inp.data_signature:
            raise ValueError("train_config.yaml data_signature differs from bound Data")
        if inp.dataset_is_remote:
            receipt = load_remote_dataset_receipt(inp.remote_data_receipt_path)
            if receipt.data_signature != inp.data_signature:
                raise ValueError(
                    "remote Data receipt signature differs from bound Data"
                )
            if receipt.dataset_path != inp.dataset_path:
                raise ValueError(
                    "remote Data receipt path differs from Train dataset_path"
                )
        if config.prompt != inference.prompt:
            raise ValueError(
                "train_config.yaml prompt must equal baseline inference_config.yaml prompt"
            )
        for key in (
            "tokenizer_source", "chat_template_source", "chat_template_hash",
            "template_kwargs", "special_token_ids",
        ):
            if getattr(config, key) != getattr(inference, key):
                raise ValueError(
                    f"train_config.yaml {key} must equal baseline "
                    "inference_config.yaml"
                )
        if (
            config.prompt_alignment.rendered_prompt
            != inference.prompt_example.rendered_prompt
        ):
            raise ValueError(
                "train_config.yaml prompt_alignment.rendered_prompt must equal "
                "baseline inference_config.yaml prompt_example.rendered_prompt"
            )
        if config.generation_backend != inp.generation_backend:
            raise ValueError(
                "train_config.yaml generation_backend differs from Run runtime"
            )
        if config.training.adaptive_evaluation != inp.adaptive_mid_training_evaluation:
            raise ValueError("train_config adaptive_evaluation must match the Run switch")
        if result.status == "succeeded" and inp.adaptive_mid_training_evaluation and not result.adaptive_training_report_path:
            raise ValueError("adaptive training must return its checkpoint Validation report")
        current_inference_config_sha256 = file_sha256(inp.inference_config_path)
        if current_inference_config_sha256 != inp.expected_inference_config_sha256:
            raise ValueError(
                "baseline inference_config.yaml bytes changed after the Train "
                "work order was created"
            )
        if config.inference_config_sha256 != inp.expected_inference_config_sha256:
            raise ValueError(
                "train_config.yaml inference_config_sha256 must exactly copy "
                "expected_inference_config_sha256"
            )
        expected_parent = inp.parent_checkpoint_path or inp.base_model
        if config.parent_model != expected_parent:
            raise ValueError("train_config.yaml parent_model breaks the model chain")
        expected_parent_kind = (
            "run_checkpoint" if inp.model_source == "checkpoint" else "baseline"
        )
        if config.parent_kind != expected_parent_kind:
            raise ValueError(
                "train_config.yaml parent_kind differs from the selected model source"
            )
        if config.parent_selection_rationale != inp.parent_selection_rationale:
            warnings.append(
                "train_config.yaml rephrased the Orchestrator's parent selection "
                "rationale; parent_model and parent_kind still match"
            )
        selected_method = get_selected_training_method(inp)
        if (not inp.training_method_pin
                and selected_method and config.training_method != selected_method):
            raise ValueError("train_config.yaml differs from the Orchestrator-selected method")
        if inp.training_method_pin:
            if config.training_method != inp.training_method_pin:
                raise ValueError("train_config.yaml violates the pinned training method")
            if config.method_diversity_status != "user_pinned":
                warnings.append(
                    "a user-pinned training method requires "
                    "method_diversity_status=user_pinned"
                )
        elif not inp.active_training_method:
            if config.method_diversity_status != "initial":
                warnings.append(
                    "the first unpinned Train iteration requires "
                    "method_diversity_status=initial"
                )
        else:
            if config.training_method != inp.active_training_method:
                suggested_method = get_selected_training_method(inp)
                if suggested_method != config.training_method:
                    raise ValueError(
                        "an unpinned method may change only when the Orchestrator "
                        "explicitly selects the next experiment method"
                    )
                from zevo.engine.method.branch import method_branch_problem
                problem = method_branch_problem(
                    inp.active_training_method, config.training_method,
                    transition=inp.branch_transition,
                )
                if inp.activation_contract.get("method_selection_owner", "orchestrator") == "orchestrator" and problem:
                    raise ValueError(problem)
                if config.method_diversity_status != "varied":
                    warnings.append(
                        "a method change records "
                        "method_diversity_status=varied"
                    )
            elif config.method_diversity_status not in {
                "retained_in_branch", "retained_for_constraints",
            }:
                warnings.append(
                    "an active unpinned method branch requires "
                    "method_diversity_status=retained_in_branch and a rationale"
                )
        for key, value in inp.method_config_pins.items():
            if config.method_config.get(key) != value:
                raise ValueError(
                    f"train_config.yaml violates pinned method_config.{key}"
                )
        for key, value in inp.loss_objective_pins.items():
            if config.loss_contract.objective_config.get(key) != value:
                raise ValueError(
                    f"train_config.yaml violates pinned loss_objective_config.{key}"
                )
        for key, value in inp.configuration_pins.items():
            if key in type(config.training).model_fields and getattr(config.training, key) != value:
                raise ValueError(f"train_config.yaml violates pinned training.{key}")
        retention = config.training.checkpoint_retention
        if (retention.strategy != "none" and inp.slurm_job.enabled
                and config.training.implementation_config.get("save_only_model") is not False):
            raise ValueError(
                "finite Slurm checkpoint retention requires realized "
                "training.implementation_config.save_only_model=false so "
                "walltime continuation preserves optimizer, scheduler, "
                "scaler, RNG, and Trainer state"
            )
        if result.status == "succeeded":
            intermediates = list(result.intermediate_checkpoints or [])
            if retention.strategy == "none" and intermediates:
                raise ValueError(
                    "TrainResult declared intermediate checkpoints while "
                    "training.checkpoint_retention.strategy=none"
                )
            if retention.strategy != "none":
                if not intermediates:
                    raise ValueError(
                        "configured checkpoint retention produced no verified "
                        "intermediate checkpoints"
                    )
                if len(intermediates) > retention.max_intermediate_checkpoints:
                    raise ValueError(
                        "TrainResult exceeds checkpoint_retention.max_intermediate_checkpoints"
                    )
            seen_intermediate_paths: set[str] = set()
            final_checkpoint = Path(result.checkpoint_path)
            if not final_checkpoint.is_absolute():
                raise ValueError("checkpoint_path must be absolute")
            for checkpoint in intermediates:
                if checkpoint.path in seen_intermediate_paths:
                    raise ValueError("intermediate checkpoint paths must be unique")
                seen_intermediate_paths.add(checkpoint.path)
                candidate = Path(checkpoint.path)
                if not candidate.is_absolute():
                    raise ValueError("intermediate checkpoint paths must be absolute")
                if (
                    candidate == final_checkpoint
                    or final_checkpoint in candidate.parents
                    or candidate in final_checkpoint.parents
                    or final_checkpoint.parent not in candidate.parents
                ):
                    raise ValueError(
                        "intermediate checkpoints must live in a separate subtree "
                        "beside the final model, never inside it or around it"
                    )
                if retention.strategy == "steps" and (
                    checkpoint.step < 1 or checkpoint.step % retention.save_steps != 0
                ):
                    raise ValueError(
                        "a step-retained checkpoint must match checkpoint_retention.save_steps"
                    )
                if retention.strategy == "epoch" and checkpoint.epoch <= 0:
                    raise ValueError("an epoch-retained checkpoint requires epoch > 0")
                if result.checkpoint_is_remote:
                    if inp.ticket_id not in checkpoint.path:
                        raise ValueError(
                            "a remote intermediate checkpoint path must contain ticket_id"
                        )
                else:
                    problem = _artifact_problem(checkpoint.path)
                    if problem:
                        raise ValueError(
                            f"intermediate checkpoint is {problem}: {checkpoint.path}"
                        )
        script_path = Path(result.train_script_path)
        if not script_path.is_absolute():
            raise ValueError("train_script_path must be absolute")
        try:
            script_body = script_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise ValueError(f"cannot read train_script_path: {exc}") from exc
        from zevo.engine.run.python_capabilities import capability_problem
        if capability_problem(str(script_path), {"zevo_train_telemetry.ZevoTrainerTelemetryCallback"},
                              "missing training telemetry callback"):
            raise ValueError(
                "train.py must import and install the system-owned "
                "ZevoTrainerTelemetryCallback"
            )
        require_suggestion_decisions(config, inp.configuration_suggestions)
        return config.model_dump(mode="json")
    return {}


def _python_memory_helper_problem(path: str) -> str:
    from zevo.engine.run.python_capabilities import capability_problem
    return capability_problem(path, {"zevo_inference_memory.gpu_memory_utilization"},
        "vLLM implementation must import and call zevo_inference_memory.gpu_memory_utilization")


def _python_stage_resume_problem(path: str) -> str:
    from zevo.engine.run.python_capabilities import capability_problem
    return capability_problem(path, {"zevo_stage_resume.run_batches"},
        "Data/custom Inference must call zevo_stage_resume.run_batches to preserve completed work")


def _python_checkpoint_helper_problem(path: str) -> str:
    from zevo.engine.run.python_capabilities import capability_problem
    return capability_problem(path, {
        "zevo_train_checkpoint.save_transformers_model_rank_zero",
        "zevo_train_checkpoint.commit_checkpoint_directory",
        "zevo_train_checkpoint.commit_training_checkpoint",
        "zevo_adaptive_training.publish_adaptive_checkpoint",
    }, "Train must call the system checkpoint transaction helper")


def _python_undefined_name_problem(path: str) -> str:
    """Cheap F821-style gate for generated programs before GPU submission."""
    try:
        source = Path(path).read_text(encoding="utf-8")
        table = symtable.symtable(source, path, "exec")
    except (OSError, SyntaxError) as exc:
        return f"cannot statically validate generated Python: {exc}"
    module_definitions = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()
    }
    allowed = module_definitions | set(dir(builtins)) | {
        "__file__", "__name__", "__package__", "__spec__",
    }
    missing: set[str] = set()

    def inspect(scope: symtable.SymbolTable) -> None:
        for symbol in scope.get_symbols():
            if (
                symbol.is_referenced()
                and symbol.is_global()
                and symbol.get_name() not in allowed
            ):
                missing.add(symbol.get_name())
        for child in scope.get_children():
            inspect(child)

    inspect(table)
    if missing:
        return "generated Python references undefined names: " + ", ".join(sorted(missing))
    return ""


def _slurm_directive_value(body: str, name: str) -> str:
    pattern = re.compile(
        rf"^\s*#SBATCH\s+--{re.escape(name)}(?:=|\s+)(\S+)",
        flags=re.MULTILINE,
    )
    match = pattern.search(body)
    return match.group(1).strip() if match else ""


def _slurm_gpu_value(value: str) -> int:
    match = re.search(r"(?::|^)(\d+)$", value.strip())
    return int(match.group(1)) if match else 0


def _slurm_stage_result_problem(
    inp: BaseModel, reported_path: str, executable_name: str,
    *, configuration_path: str = "",
) -> str:
    """Validate the auditable, finite Slurm script required by cluster stages."""
    contract = getattr(inp, "slurm_job", None)
    if not isinstance(contract, SlurmStageJobContract):
        return "stage input has no Slurm execution contract"
    if not contract.enabled:
        return (
            "non-cluster stage unexpectedly reported a Slurm script"
            if reported_path else ""
        )
    if reported_path != contract.script_path:
        return "cluster stage must report the engine-assigned Slurm script path"
    path = Path(reported_path)
    try:
        body = path.read_text(encoding="utf-8")
    except OSError as exc:
        return f"cannot read cluster stage Slurm script: {exc}"
    if contract.transport == "direct":
        from zevo.engine.run.direct_validation import validate_launch
        return validate_launch(inp, body, executable_name, configuration_path=configuration_path)
    if isinstance(inp, InferenceTaskInput):
        from zevo.engine.run.inference_launch import verify_frozen_inputs
        try:
            verify_frozen_inputs(inp.frozen_reuse_artifacts)
        except (OSError, ValueError) as exc:
            return str(exc)
        replay = inp.slurm_launch_reuse
        expected = replay.get("expected_sha256") if contract.phase == "collect" else None
        if expected and hashlib.sha256(body.encode()).hexdigest() != expected:
            return "executed Slurm launch changed during collection"
    required = (
        "#SBATCH", contract.job_name, executable_name,
        contract.status_path, contract.lifecycle_prologue,
        contract.runtime_prologue,
        f"#SBATCH --output={contract.stdout_path}",
        f"#SBATCH --error={contract.stderr_path}",
    )
    missing = [token for token in required if token not in body]
    if missing:
        return f"cluster stage Slurm script is missing {missing}"
    if body.find(contract.runtime_prologue) > body.rfind(executable_name):
        return "cluster stage must set its job-private temporary directory before the workload"
    declared_nodes = _slurm_gpu_value(_slurm_directive_value(body, "nodes"))
    if declared_nodes and declared_nodes != contract.nodes:
        return (
            f"cluster stage requests {declared_nodes} nodes; the engine resource "
            f"request requires {contract.nodes}"
        )
    if contract.nodes > 1 and declared_nodes != contract.nodes:
        return f"cluster stage must render #SBATCH --nodes={contract.nodes}"
    total_gpus = _slurm_gpu_value(_slurm_directive_value(body, "gpus"))
    per_node_gpus = max(
        _slurm_gpu_value(_slurm_directive_value(body, "gpus-per-node")),
        _slurm_gpu_value(_slurm_directive_value(body, "gres")),
    )
    if total_gpus != contract.num_gpus and per_node_gpus != contract.gpus_per_node:
        return (
            "cluster stage GPU directives differ from the engine resource "
            f"request: expected total={contract.num_gpus} or "
            f"gpus_per_node={contract.gpus_per_node}"
        )
    lowered = body.lower()
    if "sleep infinity" in lowered or "--wrap" in lowered:
        return "cluster stage Slurm script must be a finite direct job, not a holder/wrap"
    if contract.phase == "submit":
        static_problem = _python_undefined_name_problem(
            str(path.with_name(executable_name))
        )
        if static_problem:
            return static_problem
    if (contract.phase == "submit" and contract.num_gpus > 0
            and getattr(inp, "gpu_runtime_helper_path", "")):
        # These engine-owned launchers invoke the wrapper internally. All other
        # GPU stages must wrap their foreground command directly, regardless of
        # stage name (preparation, scoring, training, generation, etc.).
        from zevo.engine.run.python_capabilities import gpu_launch_problem
        problem = gpu_launch_problem(body, path.with_name(executable_name))
        if problem:
            return problem
    if (contract.phase == "submit" and getattr(inp, "stage_resume_helper_path", "")
            and executable_name in {"prepare_data.py", "predict.py"}):
        commands = "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("#"))
        if not (executable_name == "predict.py" and "zevo_parallel_inference.py" in commands):
            resume_problem = _python_stage_resume_problem(str(path.with_name(executable_name)))
            if resume_problem:
                return resume_problem
    if executable_name == "train.py":
        if not configuration_path:
            return "cluster Train must report train_config_path before submission handoff"
        try:
            train_config = load_train_config(configuration_path)
            if train_config.training.adaptive_evaluation != bool(getattr(inp, "adaptive_mid_training_evaluation", False)):
                raise ValueError("adaptive_evaluation must match the Run switch")
            validate_cluster_train_config(train_config)
            validate_train_stage_shape(
                train_config, world_size=contract.num_gpus, nodes=contract.nodes,
            )
        except (OSError, ValueError) as exc:
            return f"cluster Train configuration is invalid: {exc}"
        if contract.phase == "submit":
            train_script = str(path.with_name("train.py"))
            if getattr(inp, "response_helper_path", "") and train_config.training_method == "sft":
                from zevo.engine.run.python_capabilities import capability_problem
                response_problem = capability_problem(
                    train_script, {"zevo_training_response.validate_training_response"},
                    "Train must validate actual constructed responses with zevo_training_response",
                )
                if response_problem:
                    return response_problem
            checkpoint_problem = _python_checkpoint_helper_problem(train_script)
            if checkpoint_problem:
                return checkpoint_problem
    elif (
        executable_name == "predict.py"
        and "--adaptive-vllm-memory"
        in str(getattr(inp, "config_validation_command", ""))
    ):
        if not configuration_path:
            return (
                "cluster Inference must report inference_config_path before "
                "submission handoff"
            )
        try:
            inference_config = load_inference_config(configuration_path)
            validate_adaptive_vllm_memory_config(inference_config)
            if isinstance(inp, InferenceTaskInput):
                validate_inference_core(inference_config, inp.shared_inference_core)
        except (OSError, ValueError) as exc:
            return f"cluster Inference memory configuration is invalid: {exc}"
        predict_problem = _python_memory_helper_problem(
            str(path.with_name("predict.py"))
        )
        if predict_problem:
            return predict_problem
        if not (
            "zevo_inference_memory" in body
            and "required_free_memory_gib" in body
        ):
            return (
                "cluster Inference Slurm script must call the system-owned "
                "zevo_inference_memory.required_free_memory_gib helper for "
                "free-memory preflight"
            )
        if isinstance(inp, InferenceTaskInput) and contract.phase == "submit":
            tensor_parallel = int(
                (inference_config.implementation_config.get("llm_kwargs") or {}).get(
                    "tensor_parallel_size", 1,
                )
            )
            useful_parallel_work = (
                len(inp.suite_members) + 1 >= 4
                or inp.parallel_workload_rows >= 2000
            )
            if useful_parallel_work and contract.num_gpus >= 2 * tensor_parallel:
                required_parallel_tokens = (
                    "zevo_parallel_inference.py",
                    "--allocated-gpus",
                    "--gpus-per-worker",
                )
                if not all(token in body for token in required_parallel_tokens):
                    return (
                        "cluster Inference has capacity for independent model "
                        "replicas; submit the system-owned parallel inference "
                        "helper with the full GPU mask and suite manifest"
                    )
    return ""


def _infra_provision_summary(info: InfrastructureDeviceInfo) -> str:
    """Concise, engine-authored one-line summary of a successful provision.

    The full resolved resource plan is a structured object; its durable homes
    are ``device_info.json`` and the Ticket's ``resource_plan`` artifact meta.
    This human-facing Ticket summary deliberately does NOT dump the plan text,
    so the plan never leaks into the summary/error field on success.
    """
    plan = info.resource_plan
    provider = info.provider + (f"/{info.cloud_backend}" if info.cloud_backend else "")
    return (
        f"provision succeeded on {provider}: "
        f"num_gpus={plan.num_gpus}, min_vram_gb={plan.min_vram_gb}, "
        f"min_ram_gb={plan.min_ram_gb}, min_cpus={plan.min_cpus}, "
        f"time_limit_hours={plan.time_limit_hours}"
    )


def _extract_summary_artifact_meta(
    result: BaseModel, *, inp: BaseModel, agent_id: str, work_dir: str,
    run_id: str = "", allow_pending_model_save: bool = False,
) -> tuple[str, str, str, dict]:
    """Pull (status, summary, artifact_path, artifact_meta).

    Evaluation is special: its output is a durable metrics.json path. Read the
    file so Registry can consume the `metrics` ArtifactBinding cleanly.
    """
    status = getattr(result, "status", "succeeded")

    if status == "failed":
        # The explicit failure is the routing input for every Agent. Narrative
        # notes may mention rejected hypotheses or unrelated historical errors.
        return status, result.error_message or result.notes or "agent failed", "", {}

    contract = getattr(inp, "slurm_job", None)
    if (isinstance(contract, SlurmStageJobContract) and contract.enabled
            and contract.transport == "direct" and contract.phase == "submit"
            and not contract.previous_execution and status in {"succeeded", "degraded"}):
        return "failed", "prepared workload must return deferred for engine validation before execution", "", {}
    if (isinstance(result, InferenceResult) and status == "deferred"
        and isinstance(contract, SlurmStageJobContract)
        and contract.enabled and contract.phase == "collect"):
        # Waiting is not an artifact claim. The result-processing path below
        # verifies the exact registered workload and its live scheduler state
        # before returning ownership to the watcher. Submit and success still
        # require the full configuration/script/artifact validation.
        return status, result.notes, "", {}
    if (status == "succeeded" and isinstance(contract, SlurmStageJobContract)
        and contract.previous_execution):
        inp = inp.model_copy(update={
            "slurm_job": SlurmStageJobContract.model_validate(contract.previous_execution),
        })

    if isinstance(result, EvaluationResult):
        if status == "deferred":
            return status, result.notes, "", {}
        artifact, metrics = materialize_metrics_artifact(result.metrics_path, work_dir)
        # The durable file is the only score authority.
        score = extract_score({"score": metrics.get("score")})
        meta = dict(metrics)
        if status == "succeeded" and score is None:
            status = "failed"
            summary = (
                "evaluation reported success but metrics.json has no finite "
                "numeric `score`"
            )
        else:
            summary = result.notes or (f"score={score:.4f}" if score is not None else "")
        return status, summary, artifact, meta

    meta: dict = {}
    if isinstance(result, DataResult):
        slurm_problem = _slurm_stage_result_problem(
            inp, result.slurm_script_path, "prepare_data.py",
        )
        if status in {"succeeded", "deferred"} and slurm_problem:
            return "failed", slurm_problem, result.training_dataset_path, {}
        meta = {
            "operation": result.operation,
            "n_rows_in": result.n_rows_in,
            "n_rows_out": result.n_rows_out,
            "remote_materialization_mode": result.remote_materialization_mode,
            "remote_control_retries": result.remote_control_retries,
        }
    elif isinstance(result, InfraResult):
        meta = {
            "operation": result.operation,
            "provider": result.provider,
            "cloud_backend": getattr(result, "cloud_backend", "") or "",
            "instance_id": result.instance_id,
            "auto_release": result.auto_release,
        }
        if status in ("succeeded", "degraded"):
            problems: list[str] = []
            provision_summary = ""
            if result.operation == "provision":
                if not isinstance(inp, InfraTaskInput):
                    problems.append("provision received a non-Infrastructure input")
                if not result.device_info_path:
                    problems.append("device_info_path is empty")
                elif not Path(result.device_info_path).is_absolute():
                    problems.append("device_info_path is not absolute")
                if (
                    isinstance(inp, InfraTaskInput)
                    and result.device_info_path
                    and Path(result.device_info_path).is_absolute()
                ):
                    try:
                        info = validate_device_info(
                            result.device_info_path,
                            run_id=run_id,
                            ticket_id=result.ticket_id,
                            provider=inp.provider,
                            num_gpus=inp.num_gpus,
                            purpose=inp.purpose,
                        )
                        if info.auto_release != inp.auto_release:
                            problems.append(
                                "device_info.auto_release differs from the Ticket policy"
                            )
                        if info.provider == "cloud" and info.cloud_backend not in set(
                            inp.available_cloud_backends
                        ):
                            problems.append("device_info selected an unavailable cloud backend")
                        if (
                            info.provider == "cluster"
                            and info.resource_plan.time_limit_hours < 1
                        ):
                            problems.append("cluster resource plan requires positive wall-time")
                        if info.gpu is not None:
                            from zevo.contracts.infrastructure import meets_vram_minimum
                            short = [
                                device for device in info.gpu.devices
                                if not meets_vram_minimum(
                                    vram_mb=device.vram_mb,
                                    min_vram_gb=info.resource_plan.min_vram_gb,
                                )
                            ]
                            if short:
                                problems.append(
                                    "assigned GPU does not meet resource_plan.min_vram_gb="
                                    f"{info.resource_plan.min_vram_gb} GB (nameplate): "
                                    + ", ".join(
                                        f"index {d.index} reports {d.vram_mb} MiB" for d in short
                                    )
                                )
                        meta = {
                            "operation": result.operation,
                            "provider": info.provider,
                            "cloud_backend": info.cloud_backend,
                            "instance_id": info.instance_id,
                            "has_gpu": bool(info.gpu),
                            "gpu_count": info.gpu.gpu_count if info.gpu else 0,
                            "gpu_name": info.gpu.gpu_name if info.gpu else "",
                            "vram_gb": info.gpu.vram_gb if info.gpu else 0,
                            "cuda_version": info.cuda.cuda_version if info.cuda else "",
                            "host": info.host,
                            "dph_total": info.cost.dph_total,
                            "auto_release": info.auto_release,
                            "resource_plan": info.resource_plan.model_dump(mode="json"),
                        }
                        provision_summary = _infra_provision_summary(info)
                    except ValueError as exc:
                        problems.append(f"device_info.json is invalid: {exc}")
            else:
                if not isinstance(inp, InfraTaskInput):
                    problems.append("release received a non-Infrastructure input")
                elif (
                    result.provider != inp.provider
                    or result.instance_id != inp.instance_id
                    or result.cloud_backend != inp.cloud_backend
                ):
                    problems.append("release lifecycle identity differs from the Ticket")
            if problems:
                status = "failed"
                return (
                    status,
                    "infrastructure reported usable success but " + "; ".join(problems),
                    result.device_info_path,
                    meta,
                )
            if result.operation == "provision" and provision_summary:
                # The resolved plan's home is device_info.json / the
                # resource_plan artifact meta above. Never let the agent's
                # free-text notes carry the plan into the Ticket summary/error.
                return status, provision_summary, result.device_info_path, meta
    elif isinstance(result, TrainResult):
        slurm_problem = _slurm_stage_result_problem(
            inp, result.slurm_script_path, "train.py",
            configuration_path=result.train_config_path,
        )
        if status in {"succeeded", "deferred"} and slurm_problem:
            return "failed", slurm_problem, result.checkpoint_path, {}
        meta = {
            "n_examples": result.n_examples,
            "final_loss": result.final_loss,
            "training_seconds": result.training_seconds,
            "train_config_path": result.train_config_path,
            "tracking_url": result.tracking_url,
        }
    elif isinstance(result, InferenceResult):
        if status in {"succeeded", "deferred"} and isinstance(inp, InferenceTaskInput) and inp.shared_inference_core:
            try:
                reported = {member.name: member.inference_config_path for member in result.suite_members}
                paths = [result.inference_config_path, *[
                    reported.get(member.name) or member.inference_config_path
                    or str(Path(member.work_dir) / "inference_config.yaml")
                    for member in inp.suite_members
                ]]
                for config_path in paths:
                    validate_inference_core(load_inference_config(config_path), inp.shared_inference_core)
            except (OSError, ValueError) as exc:
                return "failed", f"shared inference core validation failed: {exc}", result.predictions_path, {}
        slurm_problem = _slurm_stage_result_problem(
            inp, result.slurm_script_path, "predict.py",
            configuration_path=result.inference_config_path,
        )
        if status in {"succeeded", "deferred"} and slurm_problem:
            return "failed", slurm_problem, result.predictions_path, {}
        meta = {
            "n_rows": result.n_rows,
            "n_requests": result.n_requests,
            "n_unparseable": result.n_unparseable,
            "inference_config_path": result.inference_config_path,
        }
        if isinstance(inp, InferenceTaskInput) and inp.reusable_predict_script_path:
            reused = _same_local_file(
                result.predict_script_path, inp.reusable_predict_script_path,
            )
            # Provenance comes from the resolved ArtifactBinding and verified
            # file bytes, never from Agent-authored echo fields.
            meta["predict_script_reuse"] = {
                "reused": reused,
                "source_path": inp.reusable_predict_script_path if reused else "",
            }
    elif isinstance(result, RegisterResult):
        # Registry may finish metadata/file work locally, or opt into the same
        # finite execution contract for an operation requiring compute.
        if result.slurm_script_path or status == "deferred" or (
            isinstance(inp, RegisterTaskInput) and inp.slurm_job.enabled
            and inp.slurm_job.phase == "collect"
        ):
            problem = _slurm_stage_result_problem(inp, result.slurm_script_path, "register.py")
            if status == "succeeded" and inp.slurm_job.phase != "collect":
                problem = "Registry compute must be submitted with deferred and collected before success"
            if status == "succeeded" and inp.slurm_job.scheduler_state != "COMPLETED":
                problem = "Registry compute has not completed successfully"
            if status in {"succeeded", "deferred"} and problem:
                return "failed", problem, "", {}
        meta = {}
        if status == "succeeded":
            problems: list[str] = []
            if not result.registry_path:
                problems.append("registry_path is empty")
            elif not Path(result.registry_path).is_absolute():
                problems.append("registry_path is not absolute")
            elif Path(result.registry_path).resolve() != (
                Path(work_dir) / "registry.yaml"
            ).resolve():
                problems.append(
                    "registry_path must be this Ticket's work_dir/registry.yaml"
                )
            if not isinstance(inp, RegisterTaskInput):
                problems.append("Registry result received a non-Registry input")
            if not run_id:
                problems.append("run_id is unavailable for version_tag validation")
            else:
                expected_tag = model_tag_for_run(run_id)
                if result.registry_path:
                    try:
                        selected = validate_registry_entry(
                            result.registry_path,
                            run_id=run_id,
                            version_tag=expected_tag,
                        )
                        if not isinstance(inp, RegisterTaskInput):
                            raise ValueError("missing Registry execution input")
                        metrics = json.loads(
                            Path(inp.metrics_path).read_text(encoding="utf-8")
                        )
                        candidate_score = extract_score(
                            {"score": metrics.get("score")}
                            if isinstance(metrics, dict) else {}
                        )
                        if candidate_score is None:
                            raise ValueError("champion metrics has no finite score")
                        expected_provenance = {
                            "base_model": inp.base_model,
                            "training_method": inp.training_method,
                            "dataset_source": inp.dataset_source,
                            "task_objective": inp.task_objective,
                            "metric": inp.metric,
                            "metric_direction": inp.metric_direction,
                        }
                        retained = selected.ticket_id == result.ticket_id
                        if not retained:
                            raise ValueError(
                                "final Registry manifest must retain this Ticket's "
                                "engine-selected Validation champion"
                            )
                        actual = {
                            key: getattr(selected, key)
                            for key in expected_provenance
                        }
                        if selected.iteration != inp.iteration:
                            raise ValueError("selected champion iteration differs")
                        if actual != expected_provenance:
                            differences = {
                                key: {
                                    "expected": expected_provenance[key],
                                    "actual": actual[key],
                                }
                                for key in expected_provenance
                                if actual[key] != expected_provenance[key]
                            }
                            raise ValueError(
                                "selected champion provenance differs: "
                                + json.dumps(differences, sort_keys=True)
                            )
                        if selected.eval.model_dump(mode="json") != metrics:
                            raise ValueError(
                                "selected champion eval differs from metrics.json"
                            )
                        if inp.model_save_policy:
                            if allow_pending_model_save and not inp.saved_model_path:
                                if (selected.model_path != inp.checkpoint_path
                                        or selected.storage != inp.model_save_policy["weights"]
                                        or selected.revision):
                                    raise ValueError("prepared registry must name the assigned checkpoint, selected storage and empty revision")
                            else:
                                if not inp.saved_model_path or selected.model_path != inp.saved_model_path:
                                    raise ValueError("selected champion differs from the engine-verified storage receipt")
                                if selected.storage != inp.model_save_policy["weights"] or selected.revision != inp.saved_model_revision:
                                    raise ValueError("selected champion storage/revision differs from the verified receipt")
                            local_model = selected.model_path
                        else:
                            if selected.storage != "local":
                                raise ValueError("external model storage requires an explicit Run save policy")
                            stored_model = Path(selected.model_path)
                            local_model = stored_model if stored_model.is_absolute() else (REPO_ROOT / stored_model).resolve()
                            model_problem = _artifact_problem(str(local_model))
                            if model_problem:
                                raise ValueError(f"selected champion model is {model_problem}: {local_model}")
                        meta = {
                            "version_tag": expected_tag,
                            "candidate_score": candidate_score,
                            "retained": retained,
                            "model_path": str(local_model) if retained else "",
                            "storage": selected.storage,
                            "revision": selected.revision,
                        }
                    except (OSError, ValueError, json.JSONDecodeError) as exc:
                        problems.append(f"registry entry schema is invalid: {exc}")
            if problems:
                status = "failed"
                return (
                    status,
                    "registry reported success but " + "; ".join(problems),
                    result.registry_path,
                    meta,
                )

    # Try common artifact fields in priority order.
    artifact = ""
    for field in (
        "training_dataset_path",  # DataResult (prepared dataset.jsonl)
        "remote_data_receipt_path",  # remote DataResult (compact local evidence)
        "scoping_result_path",    # DataResult scope_problem (auto mode)
        # A private held-out Data ticket has no training dataset; its
        # questions-only copy is the primary artifact.
        "scoring_public_path",
        "inference_data_profile_path",  # answer-free Run Setup evidence
        "checkpoint_path",    # TrainResult (model dir)
        "predictions_path",   # InferenceResult
        "metrics_path",       # EvaluationResult (the JSON file)
        "device_info_path",   # InfraResult (device_info.json)
        "registry_path",      # RegisterResult (the YAML file, less interesting)
    ):
        v = getattr(result, field, "")
        if isinstance(v, str) and v:
            artifact = v
            break
    summary = getattr(result, "notes", "") or getattr(result, "summary", "") or ""
    return status, summary, artifact, meta


def _set_current_ticket_outcome_text(
    ticket: Ticket, *, status: str, summary: str,
) -> None:
    """Persist only the current activation's summary/error on a Ticket.

    Older activation failures remain in HeartbeatResult. A later successful
    rerun must not leave its Ticket looking failed through stale error text.
    """
    ticket.summary = (summary or "")[:1000]
    ticket.error_message = (summary or "")[:2000] if status == "failed" else ""


# Every LOCAL artifact each agent produces — script(s) AND output(s) — so a
# ticket's work_products are COMPLETE + CONSISTENT, not just one file (e.g.
# inference shows predict.py + predictions.csv; train shows train.py, and
# the model which is a remote pointer). The OUTPUT is listed FIRST — that's the
# "primary" the fabrication guard checks. Evaluation is handled separately (its
# metrics are materialized to a path by _extract_summary_artifact_meta).
_TICKET_ARTIFACTS: dict[str, list[tuple[str, str]]] = {
    "infrastructure": [("device_info_path", "device_info")],
    # Optimization Data authors only Training/recipe/script. The engine appends
    # the hidden Validation artifacts after the Data result is final so lineage
    # remains convenient without granting Data access to the scoring set.
    # Private held-out Data authors only its questions-only copy.
    "data":           [("training_dataset_path", "training_dataset"),
                       ("remote_dataset_path", "training_dataset"),
                       ("remote_data_receipt_path", "remote_data_receipt"),
                       ("remote_data_profile_path", "remote_data_profile"),
                       ("remote_training_package_path", "remote_training_package"),
                       ("remote_dataset_spec_path", "remote_dataset_spec"),
                       ("prepare_script_path", "script"),
                       ("slurm_script_path", "slurm_script"),
                       # Auto mode: the derived scoring contract. Its own role,
                       # so no binding contract can ever treat it as training data.
                       ("scoping_result_path", "scoping_result"),
                       ("data_recipe_path", "data_recipe"),
                       ("validation_source_path", "validation_source"),
                       ("scoring_public_path", "scoring_questions"),
                       ("inference_data_profile_path", "inference_data_profile"),
                       ("validation_dataset_path", "validation_dataset"),
                       ("sample_submission_path", "sample_submission")],
    "train":     [("checkpoint_path", "checkpoint"), ("train_config_path", "train_config"),
                   ("adaptive_training_report_path", "adaptive_training_report"),
                   ("train_script_path", "script"),
                   ("slurm_script_path", "slurm_script"), ("log_path", "log")],
    "inference":      [("predictions_path", "predictions"),
                       ("generation_diagnostics_path", "generation_diagnostics"),
                       ("inference_config_path", "inference_config"),
                       ("predict_script_path", "script"),
                       ("slurm_script_path", "slurm_script"), ("log_path", "log")],
    "registry": [("registry_path", "registry_entry"),
                 ("register_script_path", "script"), ("slurm_script_path", "slurm_script")],
}


def _apply_run_score_monitor(
    run: Run, ticket: Ticket, result: BaseModel, meta: dict,
) -> None:
    """Update run-level score/tag fields from trusted typed outputs.

    These are the VALIDATION fields — the run's optimization signal. Held-out
    tickets skip this entirely; their numbers go through `_record_holdout_score`
    so that a test result can never be mistaken for a tuning result.
    """
    from zevo.engine.run.adaptive_training import is_checkpoint_stage
    if is_checkpoint_stage(ticket):
        return
    from zevo.engine.run.remeasurement import is_replay, is_superseded_prediction, pending
    if ticket.lane == "held_out_test" or pending(run, "optimization") or is_replay(run, ticket) or is_superseded_prediction(run, ticket):
        return

    # A component score is not the Run's model-selection score. Multi-benchmark
    # Validation is recorded only after every eligible member for the candidate
    # arrives and the engine computes the suite average.
    if isinstance(result, EvaluationResult) and len(_validation_sets(run)) > 1:
        return

    incumbent = None if run.best_validation_score is None else float(run.best_validation_score)
    if isinstance(result, EvaluationResult) and result.status == "succeeded":
        score = extract_score(meta)
        if score is not None:
            if is_better(score, incumbent, run.validation_metric_direction):
                run.best_validation_score = score
            # The Run headline is the validation-selected champion, not the
            # most recently measured candidate. The full latest series lives
            # in ScoreEvent; using it here made Runs disagree with Models after
            # Registry rejected a regression.
    elif isinstance(result, RegisterResult) and result.status == "succeeded":
        # Every candidate gets a registry row; only the retained candidate is
        # the run's winner. Pointing this field at the latest superseded row
        # made the Run page disagree with the model actually left on disk.
        if meta.get("retained") and meta.get("version_tag"):
            run.registry_version_tag = str(meta["version_tag"])
        score = extract_score(meta, meta.get("candidate_score"))
        if score is not None:
            if is_better(score, incumbent, run.validation_metric_direction):
                run.best_validation_score = score


def _sync_best_validation_score(run: Run) -> None:
    """Recompute the validation headline strictly from validation history."""
    run.best_validation_score = validation_best_score(
        run.history, run.validation_metric_direction,
    )


def _relocate_artifact(path: str, work_dir: str) -> str:
    """The claimed path, or the same artifact found under `work_dir`.

    Agents report where they think they wrote something, and that string is
    routinely a shade off the real path — an eval agent reported
    `/app/data/runs/eval-002/metrics.json` for a file that was really at
    `/app/data/runs/<run-id>/eval-002/metrics.json`. The work was done; only the
    delivery note was wrong, and failing the ticket for it fails the whole run.

    So before calling an artifact missing, look for it where the agent actually
    worked: try the claimed path's trailing segments against the ticket's work
    dir, longest first, so a nested output keeps its shape and a bare filename
    is the last resort. Only paths that stay INSIDE the work dir are accepted —
    this forgives a typo, it does not let an agent claim someone else's file.
    Returns the original path unchanged when nothing matches.
    """
    if not path:
        return path
    p = Path(path)
    if p.exists():
        return path
    wd = Path(work_dir)
    try:
        wd_real = wd.resolve()
    except OSError:
        return path
    parts = [x for x in p.parts if x not in ("/", "")]
    for i in range(len(parts)):
        cand = wd.joinpath(*parts[i:])
        if not cand.exists():
            continue
        try:
            if not str(cand.resolve()).startswith(str(wd_real)):
                continue
        except OSError:
            continue
        return str(cand)
    return path


def _referenced_paths(guarded: list[str], events: list[dict]) -> list[str]:
    """Protected paths in explicit read attempts, excluding comments/prose.

    This is tool-call evidence, not proof that a read succeeded. Sandbox access
    controls are independent; mere textual references cannot fail a result.
    """
    from zevo.engine.run.path_access import access_arguments
    inputs = [value for event in events if event.get("type") == "tool_call"
              for value in access_arguments(event)]
    hits: set[str] = set()
    for path in guarded:
        if not path:
            continue
        needle = _distinctive_suffix(Path(path))
        # Anchor at a path boundary: `suite/000/x.csv` must not match inside
        # `validation-suite/000/x.csv`.
        pattern = re.compile(r"(?<![A-Za-z0-9_.\-])" + re.escape(needle))
        if any(pattern.search(inp) for inp in inputs):
            hits.add(Path(path).name)
    return sorted(hits)


def _distinctive_suffix(p: Path) -> str:
    """The shortest trailing part of `p` that names where the file is.

    `<parent>/<name>` is enough when the parent is a real directory name. It
    is not when the parent is a suite index: the held-out lane writes
    `holdout-data-<run>/suite/000/validation_questions.csv` and the
    optimization lane `data-<run>/validation-suite/000/validation_questions.csv`,
    and `000/validation_questions.csv` matches both, which failed a clean
    candidate Inference as a held-out leak. Keep climbing past components that
    are only digits (or empty) until one carries a name.
    """
    parts = [part for part in p.parts if part not in ("/", "")]
    if len(parts) <= 1:
        return p.name
    i = len(parts) - 2
    while i > 0 and _is_layout_component(parts[i]):
        i -= 1
    return "/".join(parts[i:])


# Directory names every lane's layout reuses. `suite/000/validation_questions.csv`
# names a position inside a work dir, not which work dir: the held-out lane
# writes `holdout-data-<run>/suite/000/...` and an optimization-lane Inference
# stages its own Validation copy at `infer-<run>-002/suite/000/...`, and the
# guard failed run 8996a7da's clean candidate Inference on that collision.
# Climb until a component carries a lane or ticket identity.
_LAYOUT_COMPONENTS = frozenset({
    "suite", "validation-suite", "test-suite", "_splits", "_inputs", "files",
    "public", "private", "test", "validation", "train", "holdout", "data",
})
_SUITE_INDEX_RE = re.compile(r"^(?:suite-)?\d+$")


def _is_layout_component(part: str) -> bool:
    lowered = part.lower()
    return bool(_SUITE_INDEX_RE.match(lowered)) or lowered in _LAYOUT_COMPONENTS


def _artifact_problem(path: str) -> str:
    """Return a short reason if a claimed artifact is missing/empty, else ''.

    GenerationBackend-level guard against agents that hallucinate success without
    actually producing their output file (e.g. a lazy data agent that
    reports success but never writes dataset.jsonl). Handles both file
    artifacts (must exist + be non-empty) and directory artifacts like a
    LoRA adapter dir (must exist + contain at least one entry).
    """
    p = Path(path)
    if not p.exists():
        return "missing"
    if p.is_dir():
        try:
            if not any(p.iterdir()):
                return "an empty directory"
        except OSError:
            return "unreadable"
        return ""
    try:
        if p.stat().st_size == 0:
            return "empty"
    except OSError:
        return "unreadable"
    return ""


def _essential_artifact_fields(result: BaseModel, *, has_scoring_contract: bool = True) -> list[str]:
    """Artifacts whose absence changes execution, lineage, or measured output."""
    if isinstance(result, DataResult):
        if result.operation == "scope_problem":
            return ["scoping_result_path"]
        fields = ["scoring_public_path"] if has_scoring_contract else []
        if result.operation == "prepare_run_data":
            fields.extend([
                (
                    "remote_data_receipt_path"
                    if result.remote_dataset_path
                    else "training_dataset_path"
                ),
                "data_recipe_path",
            ])
            if has_scoring_contract:
                fields.extend(["validation_dataset_path", "inference_data_profile_path"])
            if result.remote_dataset_path:
                fields.extend([
                    "remote_dataset_spec_path", "remote_training_package_path",
                ])
            if result.slurm_script_path:
                fields.append("slurm_script_path")
            if result.validation_source_path:
                fields.append("validation_source_path")
        if result.sample_submission_path:
            fields.append("sample_submission_path")
        return fields
    if isinstance(result, TrainResult):
        fields = ["train_config_path", "train_script_path", "log_path"]
        if result.slurm_script_path:
            fields.append("slurm_script_path")
        if not result.checkpoint_is_remote:
            fields.append("checkpoint_path")
        return fields
    if isinstance(result, InferenceResult):
        fields = [
            "predictions_path", "inference_config_path",
            "generation_diagnostics_path",
        ]
        if result.slurm_script_path:
            fields.append("slurm_script_path")
        return fields
    if isinstance(result, InfraResult) and result.operation == "provision":
        return ["device_info_path"]
    if isinstance(result, RegisterResult):
        return ["registry_path"]
    return []


async def _run_remote_control_command(
    command: list[str], *, timeout: float = 900, max_attempts: int = 3,
) -> tuple[int, str]:
    """Run an idempotent SSH/SCP control command with bounded recovery.

    Dataset preparation is deliberately not called here. Repeating these
    commands can only upload immutable control files, validate/finalize an
    already prepared artifact, or download a compact receipt.
    """
    last_detail = ""
    last_code = 0
    for attempt in range(1, max_attempts + 1):
        process = await asyncio.create_subprocess_exec(
            *command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        timed_out = False
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout,
            )
        except TimeoutError:
            timed_out = True
            process.kill()
            stdout, stderr = await process.communicate()
        last_code = int(process.returncode or 0)
        last_detail = stderr.decode("utf-8", "replace")[-1200:]
        if not last_detail:
            last_detail = stdout.decode("utf-8", "replace")[-1200:]
        if not timed_out and process.returncode == 0:
            return attempt, stdout.decode("utf-8", "replace")

        lowered = last_detail.casefold()
        transient = timed_out or process.returncode == 255 or any(
            marker in lowered for marker in (
                "connection closed", "connection reset", "broken pipe",
                "connection timed out", "operation timed out",
                "connection refused", "no route to host",
                "kex_exchange_identification",
            )
        )
        if not transient or attempt == max_attempts:
            break
        _warn(
            "remote_data_control_retry",
            RuntimeError(
                f"attempt {attempt}/{max_attempts} failed"
                + (" by timeout" if timed_out else f" with exit {process.returncode}")
            ),
        )
        await asyncio.sleep(float(2 ** (attempt - 1)))

    if last_code == 0:
        raise ValueError(f"remote data control command timed out: {command[0]}")
    raise ValueError(
        f"remote data control command failed ({last_code}): {last_detail}"
    )


async def _finalize_remote_data_artifact(
    *,
    result: DataResult,
    inp: DataTaskInput,
    package_path: str,
    package_signature: str,
    work_dir: str,
) -> tuple[str, str, int, int, str, int]:
    """Finalize Data on its assigned host; retain a bounded UI sample locally."""
    try:
        info = InfrastructureDeviceInfo.model_validate_json(
            Path(inp.device_info_path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load Data remote route: {exc}") from exc
    prepared = PurePosixPath(result.remote_dataset_path)
    if not prepared.is_absolute():
        raise ValueError("remote_dataset_path must be absolute")
    profile_path = PurePosixPath(result.remote_data_profile_path)
    if not profile_path.is_absolute():
        raise ValueError("remote_data_profile_path must be absolute")
    route = info.cluster if info.provider == "cluster" else info.instance
    assigned_output = PurePosixPath(inp.remote_data_output_dir)
    for label, candidate in (
        ("remote_dataset_path", prepared),
        ("remote_data_profile_path", profile_path),
    ):
        if candidate != assigned_output and assigned_output not in candidate.parents:
            raise ValueError(
                f"{label} lies outside assigned remote_data_output_dir"
            )
    preparation_receipt = PurePosixPath(inp.remote_preparation_receipt_path)
    if preparation_receipt.parent != assigned_output:
        raise ValueError("remote preparation receipt is outside assigned output")
    # output = <run>/prepared/<intent>; verified artifacts are shared by exact
    # package identity across replacement tickets in the same Run.
    try:
        durable_run_root = assigned_output.parents[1]
    except IndexError as exc:
        raise ValueError("remote_data_output_dir has no durable Run root") from exc
    control_dir = durable_run_root / ".zevo-control" / package_signature
    final_dir = durable_run_root / "verified" / package_signature
    remote_helper = control_dir / "remote_training_data.py"
    remote_package = control_dir / "remote_training_package.json"
    remote_receipt = final_dir / "remote_data_receipt.json"
    final_dataset = final_dir / "dataset.jsonl"
    helper_path = str(Path(inp.remote_data_helper_path).resolve())
    control_retries = 0
    for command in build_upload_commands(
        info.ssh,
        sources=[helper_path, str(Path(package_path).resolve())],
        remote_dir=str(control_dir),
    ):
        attempts, _stdout = await _run_remote_control_command(command)
        control_retries += attempts - 1
    target = f"{info.ssh.user}@{info.ssh.host}"
    environment_prefix = (
        f"{route.env_setup} && "
        if route is not None and route.env_setup.strip()
        else ""
    )
    finalize = (
        f"mkdir -p -- {shlex.quote(str(final_dir))} && "
        f"{environment_prefix}python3 {shlex.quote(str(remote_helper))} finalize "
        f"--package {shlex.quote(str(remote_package))} "
        f"--prepared {shlex.quote(str(prepared))} "
        f"--output {shlex.quote(str(final_dataset))} "
        f"--receipt {shlex.quote(str(remote_receipt))} "
        f"--profile {shlex.quote(str(profile_path))} "
        f"--preparation-receipt {shlex.quote(str(preparation_receipt))}"
    )
    attempts, _stdout = await _run_remote_control_command(
        [*ssh_base_args(info.ssh), target, finalize], timeout=3600,
    )
    control_retries += attempts - 1
    attempts, _stdout = await _run_remote_control_command(build_download_command(
        info.ssh,
        remote_paths=[str(remote_receipt)],
        local_dir=str(Path(work_dir).resolve()),
    ))
    control_retries += attempts - 1
    local_receipt = str(Path(work_dir).resolve() / remote_receipt.name)
    receipt = load_remote_dataset_receipt(local_receipt)
    if receipt.data_signature != package_signature:
        raise ValueError("remote receipt data_signature differs from engine package")
    if receipt.dataset_path != str(final_dataset):
        raise ValueError("remote receipt points at an unexpected dataset path")
    from zevo.engine.dataset_preview import remote_training_preview
    await remote_training_preview(
        info=info, dataset_path=receipt.dataset_path, receipt_path=local_receipt,
    )
    return (
        receipt.dataset_path,
        local_receipt,
        receipt.n_rows,
        receipt.decontamination_removed_rows,
        receipt.materialization_mode,
        control_retries,
    )


def _references_remote_directory(value: Any, directory: PurePosixPath) -> bool:
    if isinstance(value, dict):
        return any(
            _references_remote_directory(item, directory)
            for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(
            _references_remote_directory(item, directory) for item in value
        )
    if not isinstance(value, str) or not value.startswith("/"):
        return False
    candidate = PurePosixPath(value)
    return candidate == directory or directory in candidate.parents


async def _trash_unreferenced_failed_remote_data(
    *,
    run: Run,
    ticket: Ticket,
    inp: DataTaskInput,
    current_dataset_path: str,
    session: AsyncSession,
) -> list[str]:
    """Move abandoned failed-ticket copies into recoverable remote trash."""
    try:
        info = InfrastructureDeviceInfo.model_validate_json(
            Path(inp.device_info_path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return []
    route = info.cluster if info.provider == "cluster" else info.instance
    if route is None:
        return []
    assigned_output = PurePosixPath(inp.remote_data_output_dir)
    durable_run_root = assigned_output.parents[1]
    current_dataset = PurePosixPath(current_dataset_path)

    run_tickets = (await session.execute(
        select(Ticket).where(Ticket.run_id == run.id)
    )).scalars().all()
    ticket_ids = [row.id for row in run_tickets]
    work_products = (
        (await session.execute(
            select(WorkProduct).where(WorkProduct.ticket_id.in_(ticket_ids))
        )).scalars().all()
        if ticket_ids else []
    )
    active_tickets = [
        row for row in run_tickets
        if row.status in {
            "queued", "running", "repairing", "awaiting_input", "waiting_external",
        }
    ]
    failed_data = [
        row for row in run_tickets
        if row.id != ticket.id
        and row.agent_id == "data"
        and row.status in {"failed", "cancelled", "skipped"}
    ]
    if not failed_data:
        return []
    failed_ids = [row.id for row in failed_data]
    results = (await session.execute(
        select(HeartbeatResult)
        .where(HeartbeatResult.ticket_id.in_(failed_ids))
        .order_by(HeartbeatResult.created_at.desc())
    )).scalars().all()
    results_by_ticket: dict[str, list[HeartbeatResult]] = {}
    for row in results:
        results_by_ticket.setdefault(row.ticket_id, []).append(row)

    trashed: list[str] = []
    target = f"{info.ssh.user}@{info.ssh.host}"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for failed in failed_data:
        for heartbeat_result in results_by_ticket.get(failed.id, []):
            output = dict(heartbeat_result.output or {})
            dataset_value = str(output.get("remote_dataset_path") or "")
            profile_value = str(output.get("remote_data_profile_path") or "")
            if not dataset_value.startswith("/") or not profile_value.startswith("/"):
                continue
            dataset = PurePosixPath(dataset_value)
            profile = PurePosixPath(profile_value)
            directory = dataset.parent
            if profile.parent != directory:
                continue
            if (
                dataset == current_dataset
                or directory == assigned_output
                or assigned_output in directory.parents
            ):
                continue
            # Never let an Agent-reported path widen cleanup scope. Old layouts
            # included the Ticket id in the artifact directory; require it.
            if failed.id not in directory.parts:
                continue
            allowed = (
                durable_run_root in directory.parents
                or PurePosixPath(route.workdir) in directory.parents
            )
            if not allowed:
                continue
            if any(
                _references_remote_directory(
                    {"path": product.path, "meta": product.meta}, directory,
                )
                for product in work_products
            ):
                continue
            if any(
                _references_remote_directory(
                    {"inputs": active.inputs, "payload": active.payload}, directory,
                )
                for active in active_tickets
            ):
                continue
            receipt_path = str(output.get("remote_data_receipt_path") or "")
            if receipt_path and Path(receipt_path).is_file():
                try:
                    receipt = load_remote_dataset_receipt(receipt_path)
                except ValueError:
                    continue
                if _references_remote_directory(receipt.dataset_path, directory):
                    continue

            trash = (
                durable_run_root / ".trash"
                / f"{failed.id}-{timestamp}"
            )
            command = (
                f"if [ ! -e {shlex.quote(str(directory))} ]; then "
                "echo ZEVO_ABSENT; "
                f"elif find {shlex.quote(str(directory))} -type f "
                "\\( -name preparation_receipt.json -o "
                "-name remote_data_receipt.json \\) -print -quit | grep -q .; then "
                "echo ZEVO_RETAINED_RECEIPT; "
                "else "
                f"mkdir -p -- {shlex.quote(str(trash.parent))} && "
                f"mv -- {shlex.quote(str(directory))} {shlex.quote(str(trash))} && "
                "echo ZEVO_TRASHED; "
                "fi"
            )
            _attempts, command_output = await _run_remote_control_command(
                [*ssh_base_args(info.ssh), target, command],
            )
            if "ZEVO_RETAINED_RECEIPT" in command_output:
                session.add(TicketNotice(
                    ticket_id=failed.id,
                    code="data.remote_artifacts_retained",
                    severity="info",
                    body=(
                        "A replacement Data Ticket succeeded, but prior remote "
                        "artifacts were retained because a durable receipt still "
                        f"references `{directory}`."
                    ),
                ))
                break
            if "ZEVO_TRASHED" not in command_output:
                break
            trashed.append(f"{directory} -> {trash}")
            session.add(TicketNotice(
                ticket_id=failed.id,
                code="data.remote_artifacts_trashed",
                severity="info",
                body=(
                    "A replacement Data Ticket succeeded. Unreferenced remote "
                    f"artifacts were moved to recoverable trash: `{trash}`."
                ),
            ))
            break
    return trashed


class DataOutputValidationError(ValueError):
    """An agent-owned Data artifact can be corrected on the same Ticket."""


def _validate_remote_data_output(result: DataResult, inp: DataTaskInput):
    try:
        if result.remote_training_package_path or result.remote_data_receipt_path:
            raise ValueError("Data cannot author engine-owned remote package/receipt")
        spec = load_remote_dataset_spec(result.remote_dataset_spec_path)
        from zevo.engine.remote_training_data import validate_source_selection
        validate_source_selection(
            spec, dataset_id=inp.dataset if looks_like_hub_id(inp.dataset) else "",
            dataset_split=inp.dataset_split or "train", dataset_config=inp.dataset_config,
            source_identity=inp.expected_source_identity,
            source_fingerprint=inp.expected_source_fingerprint,
        )
        if getattr(spec.source, "kind", "") == "synthetic" and not inp.recipe_intent.teacher_distillation.enabled:
            raise ValueError("synthetic remote data requires enabled teacher_distillation")
        if spec.training_method != inp.training_method:
            raise ValueError("remote dataset spec training method differs from the work order")
        recipe = load_data_recipe(result.data_recipe_path)
        if recipe.source_identity != inp.expected_source_identity:
            raise ValueError("remote data recipe source identity differs from the work order")
        if recipe.source_fingerprint != remote_source_fingerprint(spec):
            raise ValueError(
                "remote data recipe fingerprint does not bind the realized source"
            )
        from zevo.contracts.data import validate_synthesis_authorization
        validate_synthesis_authorization(recipe, inp.recipe_intent,
            generated_rows=result.synthesis_generated_rows,
            teacher_model=result.synthesis_teacher_model,
            synthetic_source=spec.source.kind == "synthetic")
    except (ValueError, OSError) as exc:
        raise DataOutputValidationError(f"Data output validation failed: {exc}") from exc
    return spec, recipe


def _training_scoring_shingles(run: Run) -> list[list[str]]:
    from zevo.holdout_storage import resolve_asset

    # Build all Validation + Test exclusions behind the system boundary, after
    # Data selection. Rebuild from frozen assets for old Runs too; never put
    # scoring text or answers into the agent's work order.
    scoring_groups: set[tuple[str, ...]] = set()
    for key, members in (("validation_set", _validation_sets(run.holdout or {})), ("test_set", _heldout_test_sets(run))):
        for member in members:
            source = str(member.get(key) or "")
            if not source:
                raise ValueError("scoring contract missing source for decontamination")
            scoring_groups.update(tuple(g) for g in scoring_record_shingles(
                resolve_asset(source), excluded_fields=list(member.get("answer_fields") or [])))
    return [list(g) for g in sorted(scoring_groups)]



async def _bind_system_validation_artifacts(
    result: DataResult, *, run: Run, ticket: Ticket, work_dir: str,
    inp: DataTaskInput, session: AsyncSession,
) -> DataResult:
    """Attach frozen Validation artifacts only after Data has completed.

    The Data invocation is deliberately unable to see these paths. This system
    step strips answers, profiles the public question shape, and binds the raw
    full Validation view for trainer-side eval only after the selected training
    artifact and recipe already exist.
    """
    holdout = dict(run.holdout or {})
    fingerprint_version = int(holdout.get("semantic_fingerprint_version") or
                              (0 if holdout.get("test_semantic_fingerprints") else 2))
    if holdout.get("test_semantic_fingerprints") and fingerprint_version not in {2, 3}:
        raise ValueError("This Run uses legacy scoring fingerprints. Start a new Run to rebuild its protected scoring contract before preparing Training data.")
    if inp.device_info_path and not result.remote_dataset_path:
        raise ValueError(
            "Training data must stay on the assigned remote data plane"
        )
    validation_suite = _validation_sets(holdout)
    if not validation_suite and getattr(run, "mode", "") == "single_stage":
        if any((result.validation_source_path, result.validation_dataset_path,
                result.scoring_public_path, result.inference_data_profile_path,
                result.sample_submission_path, result.system_scoring_duplicates_removed)):
            raise DataOutputValidationError("standalone Data without a scoring contract cannot report scoring artifacts")
        if not result.remote_dataset_path:
            return result
        spec, recipe = _validate_remote_data_output(result, inp)
        package = build_remote_training_package(spec=spec, recipe=recipe.model_dump(mode="json"),
            prepare_script_path=result.prepare_script_path, blocked_semantic_fingerprints=[],
            data_intent_signature=inp.data_intent_signature, recipe_path=result.data_recipe_path,
            semantic_fingerprint_version=3)
        package_path = str(Path(work_dir) / "remote_training_package.json")
        Path(package_path).write_text(package.model_dump_json(indent=2))
        dataset, receipt_path, rows, removed, mode, retries = await _finalize_remote_data_artifact(
            result=result, inp=inp, package_path=package_path,
            package_signature=package.data_signature, work_dir=work_dir)
        return result.model_copy(update={"remote_training_package_path": package_path,
            "remote_data_receipt_path": receipt_path, "remote_dataset_path": dataset,
            "n_rows_out": rows, "system_scoring_duplicates_removed": removed,
            "remote_materialization_mode": mode, "remote_control_retries": retries})
    if not validation_suite:
        raise ValueError("engine Validation suite is empty after Data selection")
    primary = validation_suite[0]
    validation_source = str(primary.get("validation_set") or "")
    answer_fields = list(primary.get("answer_fields") or [])
    sample_submission = str(primary.get("sample_submission") or "")
    if not validation_source or not answer_fields or not sample_submission:
        raise ValueError(
            "engine Validation contract is incomplete after Data selection"
        )

    blocked_shingles = _training_scoring_shingles(run)

    sanitized = None
    remote_package_path = ""
    remote_receipt_path = ""
    remote_dataset_path = result.remote_dataset_path
    remote_rows = int(result.n_rows_out or 0)
    remote_removed = 0
    remote_materialization_mode = ""
    remote_control_retries = 0
    if result.remote_dataset_path:
        spec, recipe = _validate_remote_data_output(result, inp)
        blocked = semantic_record_fingerprints(validation_source, semantic_fingerprint_version=fingerprint_version)
        blocked.update(str(value) for value in (
            holdout.get("test_semantic_fingerprints") or []
        ) if value)
        package = build_remote_training_package(
            spec=spec,
            recipe=recipe.model_dump(mode="json"),
            prepare_script_path=result.prepare_script_path,
            blocked_semantic_fingerprints=blocked,
            blocked_scoring_shingles=blocked_shingles,
            data_intent_signature=inp.data_intent_signature,
            recipe_path=result.data_recipe_path,
            semantic_fingerprint_version=fingerprint_version,
        )
        package_file = Path(work_dir) / "remote_training_package.json"
        package_file.write_text(package.model_dump_json(indent=2) + "\n", encoding="utf-8")
        remote_package_path = str(package_file.resolve())
        (
            remote_dataset_path,
            remote_receipt_path,
            remote_rows,
            remote_removed,
            remote_materialization_mode,
            remote_control_retries,
        ) = await _finalize_remote_data_artifact(
            result=result,
            inp=inp,
            package_path=remote_package_path,
            package_signature=package.data_signature,
            work_dir=work_dir,
        )
    else:
        sanitized = sanitize_training_against_scoring(
            training_dataset=result.training_dataset_path,
            validation_source=validation_source,
            blocked_scoring_shingles=blocked_shingles,
            semantic_fingerprint_version=fingerprint_version,
            blocked_fingerprints=list(
                holdout.get("test_semantic_fingerprints") or []
            ),
            out_dir=work_dir,
        )

    # Prepare every member behind the same engine boundary. Only the primary
    # artifacts are returned through DataResult for Train compatibility; the
    # complete suite is persisted on Run and used by engine-created validation
    # mirror tickets.
    prepared_suite: list[dict[str, Any]] = []
    for index, raw_item in enumerate(validation_suite):
        item = dict(raw_item)
        source = str(item.get("validation_set") or "")
        fields = list(item.get("answer_fields") or [])
        submission = str(item.get("sample_submission") or "")
        if not source or not fields or not submission:
            raise ValueError(
                f"engine Validation contract {item.get('name')!r} is incomplete "
                "after Data selection"
            )
        public = str(item.get("public") or "")
        profile = str(item.get("inference_data_profile") or "")
        if not (
            public and profile and Path(public).is_file() and Path(profile).is_file()
        ):
            prepared = materialize_system_scoring_artifacts(
                scoring_source=source,
                answer_fields=fields,
                sample_submission=submission,
                out_dir=str(Path(work_dir) / "validation-suite" / f"{index:03d}"),
            )
            public = prepared.questions_path
            profile = prepared.profile_path
            source = prepared.validation_dataset_path
            submission = prepared.sample_submission_path
        item.update({
            "validation_set": source,
            "sample_submission": submission,
            "public": public,
            "inference_data_profile": profile,
        })
        prepared_suite.append(item)

    primary = prepared_suite[0]
    validation_source = str(primary["validation_set"])
    answer_fields = list(primary["answer_fields"])
    sample_submission = str(primary["sample_submission"])
    public = str(primary["public"])
    profile = str(primary["inference_data_profile"])
    holdout.update({
        "validation_sets": prepared_suite,
        "validation_set": validation_source,
        "validation_answer_fields": answer_fields,
        "validation_sample_submission": sample_submission,
        "validation_public": public,
        "inference_data_profile": profile,
    })
    run.holdout = holdout

    if result.remote_dataset_path:
        session.add(TicketNotice(
            ticket_id=ticket.id,
            code="data.remote_artifact_finalized",
            severity="info",
            body=(
                f"Verified remote Training data at `{remote_dataset_path}`; "
                f"storage={remote_materialization_mode}; removed "
                f"{remote_removed} held-out duplicate row(s); recovered "
                f"{remote_control_retries} transient SSH control failure(s)."
            ),
        ))
        try:
            trashed = await _trash_unreferenced_failed_remote_data(
                run=run,
                ticket=ticket,
                inp=inp,
                current_dataset_path=remote_dataset_path,
                session=session,
            )
            if trashed:
                session.add(TicketNotice(
                    ticket_id=ticket.id,
                    code="data.superseded_artifacts_trashed",
                    severity="info",
                    body=(
                        "Moved unreferenced failed-ticket artifacts to "
                        "recoverable remote trash:\n- " + "\n- ".join(trashed)
                    ),
                ))
        except Exception as exc:  # noqa: BLE001
            _warn("remote_data_cleanup", exc)
            session.add(TicketNotice(
                ticket_id=ticket.id,
                code="data.superseded_cleanup_deferred",
                severity="warning",
                body=(
                    "Remote Training data was finalized successfully, but "
                    f"superseded-artifact cleanup was deferred: {exc}"
                )[:8000],
            ))

    return result.model_copy(update={
        "training_dataset_path": sanitized.path if sanitized is not None else "",
        "remote_dataset_path": remote_dataset_path,
        "remote_data_receipt_path": remote_receipt_path,
        "remote_training_package_path": remote_package_path,
        "n_rows_out": remote_rows if sanitized is None else result.n_rows_out,
        "system_scoring_duplicates_removed": (
            sanitized.removed_scoring_duplicates if sanitized is not None else remote_removed
        ),
        "decontamination_checked": True,
        "decontamination_removed_rows": (
            sanitized.removed_scoring_duplicates if sanitized is not None else remote_removed
        ),
        "remote_materialization_mode": remote_materialization_mode,
        "remote_control_retries": remote_control_retries,
        "validation_source_path": validation_source,
        "validation_answer_fields": answer_fields,
        # This is the frozen raw scoring population. Train owns any temporary
        # conversion into its method-specific eval representation.
        "validation_dataset_path": validation_source,
        "scoring_public_path": public,
        "inference_data_profile_path": profile,
        "sample_submission_path": sample_submission,
    })


def _tabular_shape(path: str) -> tuple[int, set[str]] | None:
    """Read count/columns for formats whose semantics we can verify exactly."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".csv":
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = list(reader)
            return len(rows), set(reader.fieldnames or [])
    if suffix == ".jsonl":
        # Iterate physical file records. str.splitlines() also treats U+2028
        # and U+2029 inside valid JSON strings as row separators and used to
        # reject otherwise-correct Data artifacts.
        with source.open("r", encoding="utf-8") as handle:
            rows = [json.loads(line) for line in handle if line.strip()]
    elif suffix == ".json":
        loaded = json.loads(source.read_text(encoding="utf-8"))
        rows = loaded if isinstance(loaded, list) else []
    else:
        return None
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path} must contain tabular object records")
    fields = set().union(*(set(row) for row in rows)) if rows else set()
    return len(rows), fields


# --------------------- the runner ---------------------------------------

_SLURM_TERMINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}


def _deferred_collect_problem(contract, row):
    """A premature collect may wait for its exact, still-live workload."""
    if contract.phase != "collect":
        return None
    state = str((row.meta or {}).get("scheduler_state") or "").strip().upper().split("+")[0].split(" ")[0]
    if row.id == contract.bookkeeping_row_id and row.instance_id == contract.job_id and state in {"PENDING", "CONFIGURING", "RUNNING", "COMPLETING", "SUSPENDED"}:
        return None
    return {
        "declared": "a live registered workload or a newly registered continuation Slurm job",
        "reported": f"deferred collect cannot wait on job {row.instance_id} in state {state or 'UNKNOWN'}",
    }


def _is_resource_request(meta: dict[str, Any]) -> bool:
    """Recognize the generic marker plus legacy finite-stage rows."""
    return bool(meta.get("resource_request") or meta.get("stage_job"))


async def _latest_slurm_resource_request(
    session: AsyncSession, ticket: Ticket,
) -> InfraInstance | None:
    """Return the newest Slurm resource request for this exact Ticket."""
    rows = (await session.execute(
        select(InfraInstance)
        .where(
            InfraInstance.run_id == ticket.run_id,
            InfraInstance.ticket_id == ticket.id,
            InfraInstance.instance_id != "",
        )
        .order_by(InfraInstance.created_at.desc())
        .limit(5)
    )).scalars().all()
    return next(
        (row for row in rows if _is_resource_request(dict(row.meta or {}))),
        None,
    )


async def _slurm_watcher_job_is_current(
    session: AsyncSession, ticket: Ticket, payload: dict[str, Any],
) -> bool:
    """Accept a terminal-workload wake only for the newest committed JOBID."""
    expected_job_id = str(payload.get("job_id") or "")
    current_job = await _latest_slurm_resource_request(session, ticket)
    current_meta = dict(current_job.meta or {}) if current_job is not None else {}
    current_state = str(current_meta.get("scheduler_state") or "").upper()
    current_state = current_state.split()[0].rstrip("+") if current_state else ""
    return bool(
        expected_job_id
        and current_job is not None
        and current_job.instance_id == expected_job_id
        and bool(current_meta.get("submission_committed"))
        and not current_meta.get("superseded_by_instruction_id")
        and (not payload.get("resource_row_id") or payload["resource_row_id"] == current_job.id)
        # A finished workload can retain its allocation for the next stage.
        and current_state in _SLURM_TERMINAL_STATES
    )


async def _automatic_wakeup_waits_for_slurm(
    session: AsyncSession, ticket: Ticket, source: str,
) -> bool:
    """Recheck queued reminders after submission releases the Ticket lock."""
    if source not in {"cron", "handoff", "assignment", "reconciler"}:
        return False
    row = await _latest_slurm_resource_request(session, ticket)
    if row is None:
        return False
    meta = dict(row.meta or {})
    state = str(meta.get("scheduler_state") or "").upper().split("+")[0].split(" ")[0]
    return bool(
        meta.get("submission_committed")
        and row.released_at is None
        and not meta.get("superseded_by_instruction_id")
        and state not in _SLURM_TERMINAL_STATES
    )


def _slurm_stage_implementation_sha256(contract: SlurmStageJobContract) -> str:
    """Hash the submitted wrapper and the generated program it launches."""
    executable = {
        "data": "prepare_data.py",
        "train": "train.py",
        "inference": "predict.py",
        "evaluation": "evaluation-bundle.sha256",
        "registry": "register.py",
    }.get(contract.stage)
    if not executable:
        raise ValueError(f"unsupported Slurm stage implementation: {contract.stage!r}")
    paths = [Path(contract.script_path), Path(contract.script_path).with_name(executable)]
    digest = hashlib.sha256()
    for path in paths:
        try:
            body = path.read_bytes()
        except OSError as exc:
            raise ValueError(f"cannot hash generated stage implementation: {exc}") from exc
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(body)
        digest.update(b"\0")
    return digest.hexdigest()


async def _submit_validated_slurm_stage(
    session: AsyncSession,
    *,
    run: Run,
    ticket: Ticket,
    inp: BaseModel,
    heartbeat_id: str,
    remote_train_config_path: str = "",
    prepared_config_paths: tuple[str, ...] = (),
) -> InfraInstance:
    """Recover pre-publication deadlocks without rerunning the agent or sbatch.

    A savepoint isolates submission writes from result processing. PostgreSQL
    deadlocks abort the statement's transaction: merely catching the exception
    leaves refresh()/failure handling unusable until that savepoint rolls back.
    Never replay once the remote command may have published a workload.
    """
    if getattr(getattr(inp, "slurm_job", None), "transport", "slurm") == "direct":
        from zevo.engine.run.direct_jobs import submit
        return await submit(session, run=run, ticket=ticket, inp=inp,
                            heartbeat_id=heartbeat_id, remote_train_config_path=remote_train_config_path,
                            prepared_config_paths=prepared_config_paths)
    from sqlalchemy.exc import DBAPIError

    for attempt in range(3):
        publication = {"attempted": False}
        try:
            async with session.begin_nested():
                return await _submit_validated_slurm_stage_once(
                    session, run=run, ticket=ticket, inp=inp,
                    heartbeat_id=heartbeat_id, publication=publication,
                    **({"remote_train_config_path": remote_train_config_path} if remote_train_config_path else {}),
                )
        except DBAPIError as exc:
            # begin_nested can itself fail while flushing caller-owned writes.
            # Do not silently discard those writes and pretend submission worked.
            if not session.is_active:
                raise
            code = getattr(exc.orig, "sqlstate", None) or getattr(exc.orig, "pgcode", None)
            if code != "40P01" or publication["attempted"] or attempt == 2:
                raise
            await session.refresh(run)
            await session.refresh(ticket)
            if run.status in TERMINAL_RUN_STATUSES or ticket.status == "cancelled":
                raise ValueError("Slurm submission cancelled while retrying allocation update") from exc
            _warn("slurm_submission_deadlock_retry",
                  RuntimeError(f"heartbeat={heartbeat_id} retry={attempt + 1}/2 before remote publication"))
            await asyncio.sleep(0.1 * (attempt + 1))


async def _submit_validated_slurm_stage_once(
    session: AsyncSession,
    *,
    run: Run,
    ticket: Ticket,
    inp: BaseModel,
    heartbeat_id: str,
    publication: dict,
    remote_train_config_path: str = "",
) -> InfraInstance:
    """Commit one prepared cluster stage after its typed result validates.

    The Agent prepares and uploads the files.  The engine owns the irreversible
    ``sbatch`` call so an invalid Result, configuration, or script can never
    leave an unowned GPU job behind.
    """
    contract = getattr(inp, "slurm_job", None)
    device_info_path = str(getattr(inp, "device_info_path", "") or "")
    if not isinstance(contract, SlurmStageJobContract) or not contract.enabled:
        raise ValueError("engine Slurm commit requires an enabled stage contract")
    if contract.phase != "submit":
        raise ValueError("engine Slurm commit is valid only during submit phase")
    previous = await _latest_slurm_resource_request(session, ticket)
    from zevo.engine.run.stage_continuation import authorized as continuation_authorized
    walltime_resume = continuation_authorized(ticket, previous)
    resume_proof = dict((previous.meta or {}).get("training_continuation") or (previous.meta or {}).get("stage_continuation") or {}) if walltime_resume else {}
    training_digest = ""
    if isinstance(inp, TrainTaskInput):
        from zevo.engine.run.repair_progress import verify_repair_training_config
        from zevo.engine.run.adaptive_training import checkpoint_resume_authorized
        verify_repair_training_config(previous, Path(contract.script_path).with_name("train_config.yaml"),
            train_input=inp, continuation=walltime_resume or checkpoint_resume_authorized(run, ticket, previous))
        if previous is not None and not walltime_resume and not checkpoint_resume_authorized(run, ticket, previous):
            from zevo.engine.run.training_continuation import verify_declared_repair_resume
            await verify_declared_repair_resume(session, ticket, previous,
                Path(contract.script_path).with_name("train_config.yaml"))
        training_digest = hashlib.sha256(Path(contract.script_path).with_name("train_config.yaml").read_bytes()).hexdigest()
        if walltime_resume and training_digest != resume_proof["config_sha256"]:
            raise ValueError("walltime continuation must preserve the frozen training configuration")
        if walltime_resume:
            from types import SimpleNamespace
            from zevo.contracts.train import TrainingContinuation
            from zevo.engine.run.training_continuation import verify_request
            expected = {key: resume_proof[key] for key in TrainingContinuation.model_fields}
            if inp.continuation is None or inp.continuation.model_dump() != expected:
                raise ValueError("submit input lost or changed its verified resume binding")
            # Check again immediately before allocation: shared state may have
            # been removed or altered while this activation prepared its script.
            await verify_request(session, ticket,
                inp.model_copy(update={"slurm_job": SlurmStageJobContract.model_validate(contract.previous_execution)}),
                SimpleNamespace(continuation=inp.continuation,
                    train_config_path=str(Path(contract.script_path).with_name("train_config.yaml"))), previous)
    if contract.attempt == 1:
        if previous is not None:
            raise ValueError("a Slurm resource request already exists for this Ticket")
    else:
        previous_meta = dict(previous.meta or {}) if previous is not None else {}
        from zevo.engine.run.remeasurement import restarts_workload
        measurement_restart = restarts_workload(run, ticket.id, previous.id if previous is not None else "")
        from zevo.engine.run.adaptive_training import checkpoint_resume_authorized
        checkpoint_resume = checkpoint_resume_authorized(run, ticket, previous)
        previous_state = str(previous_meta.get("scheduler_state") or "").upper()
        previous_state = previous_state.split()[0].rstrip("+") if previous_state else ""
        if (
            previous is None
            or previous.id != contract.retry_of_bookkeeping_row_id
            or previous.instance_id != contract.retry_of_job_id
        ):
            raise ValueError("the Slurm retry no longer supersedes the newest Ticket job")
        if contract.restart_instruction_id:
            instruction = await session.get(RunInstruction, contract.restart_instruction_id)
            if instruction is None or instruction.run_id != run.id:
                raise ValueError("replacement instruction does not belong to this Run")
        if (previous_state not in _SLURM_TERMINAL_STATES
            or (previous_state == "COMPLETED" and not contract.restart_instruction_id and not measurement_restart
                and not (ticket.agent_id == "train" and (previous_meta.get("training_completion_repair")
                    or checkpoint_resume or walltime_resume))
                and not execution_retry_authorized(previous_meta))):
            raise ValueError("Slurm replacement requires the prior workload to be terminal")
        if int(previous_meta.get("execution_attempt") or 1) + 1 != contract.attempt:
            raise ValueError("the Slurm retry attempt is not consecutive")
    try:
        info = InfrastructureDeviceInfo.model_validate_json(
            Path(device_info_path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load the validated cluster route: {exc}") from exc
    if info.provider != "cluster" or info.cluster is None:
        raise ValueError("engine Slurm commit requires a cluster device route")
    try:
        local_script_sha256 = hashlib.sha256(
            Path(contract.script_path).read_bytes()
        ).hexdigest()
    except OSError as exc:
        raise ValueError(f"cannot hash the validated Slurm script: {exc}") from exc
    implementation_sha256 = _slurm_stage_implementation_sha256(contract)
    if previous is not None:
        previous_implementation_sha256 = str(
            (previous.meta or {}).get("implementation_sha256") or ""
        )
        if (
            previous_implementation_sha256
            and previous_implementation_sha256 == implementation_sha256
            and not measurement_restart and not checkpoint_resume and not walltime_resume
            and not execution_retry_authorized(previous.meta or {})
            and not resumable_stage_interruption(ticket, previous)
        ):
            raise ValueError(
                "a failed Slurm job may be re-executed only after its generated "
                "stage implementation changes"
            )

    from zevo.engine.run.remote_jobs import _ssh

    if training_digest:
        from zevo.engine.run.training_continuation import verify_remote_config
        remote_train_config_path = remote_train_config_path or str(
            PurePosixPath(contract.remote_work_dir) / "train_config.yaml")
        await verify_remote_config(info, contract.remote_work_dir,
                                   remote_train_config_path, training_digest)

    from zevo.engine.run.gpu_controller import submit_workload
    launch_snapshot = {}
    if isinstance(inp, InferenceTaskInput):
        from zevo.engine.run.inference_launch import snapshot, verify_frozen_inputs
        verify_frozen_inputs(inp.frozen_reuse_artifacts)
        expected_launch = (inp.slurm_launch_reuse.get("expected_sha256")
                           if contract.phase == "collect" else None)
        if expected_launch and expected_launch != local_script_sha256:
            raise ValueError("reused Slurm launch changed before submission")
        launch_snapshot = snapshot(inp, Path(contract.script_path).read_text())
    job_id, controller_meta = await submit_workload(
        session, run=run, ticket=ticket, contract=contract, info=info,
        heartbeat_id=heartbeat_id, sha256=local_script_sha256, publication=publication,
        continuation=resume_proof,
    )

    if launch_snapshot and job_id:
        from zevo.engine.run.inference_launch import effective_snapshot
        controller_body = controller_meta.get("controller_script_snapshot")
        if controller_body:
            launch_snapshot = effective_snapshot(launch_snapshot, controller_body,
                controller_meta.get("controller_workload_launch", "legacy_bash"))
        else:
            # Submission can proceed, but missing allocation evidence cannot
            # be advertised to later tickets as a verified replay template.
            launch_snapshot = {}
    gpu = info.gpu
    row = InfraInstance(
        instance_id=job_id,
        provider="cluster",
        status="provisioning",
        run_id=run.id,
        ticket_id=ticket.id,
        gpu_name=(gpu.gpu_name if gpu is not None else ""),
        gpu_count=contract.num_gpus,
        vram_gb=(gpu.vram_gb if gpu is not None else 0),
        dph=0.0,
        ssh_host=info.ssh.host,
        ssh_port=info.ssh.port,
        ssh_user=info.ssh.user,
        meta={
            "auto_release": True,
            "resource_request": True,
            "stage": contract.stage,
            "scheduler_state": "PENDING",
            "nodes": contract.nodes,
            "gpus_per_node": contract.gpus_per_node,
            "remote_script": contract.remote_script_path,
            "remote_workdir": contract.remote_work_dir,
            "status_path": contract.status_path,
            "submission_heartbeat_id": heartbeat_id,
            "execution_attempt": contract.attempt,
            "retry_of_bookkeeping_row_id": contract.retry_of_bookkeeping_row_id,
            "retry_of_job_id": contract.retry_of_job_id,
            "script_sha256": local_script_sha256,
            "implementation_sha256": implementation_sha256,
            **({"training_config_sha256": training_digest,
                "training_config_snapshot": Path(contract.script_path).with_name("train_config.yaml").read_bytes().decode("utf-8"),
                "training_config_local_path": str(Path(contract.script_path).with_name("train_config.yaml")),
                "training_config_remote_path": remote_train_config_path or
                    str(PurePosixPath(contract.remote_work_dir) / "train_config.yaml")}
               if training_digest else {}),
            **({"resumed_from": resume_proof} if resume_proof else {}),
            **({"inference_launch": launch_snapshot, "inference_launch_reuse": inp.slurm_launch_reuse, "frozen_reuse_artifacts": inp.frozen_reuse_artifacts} if launch_snapshot else {}),
            **controller_meta,
        },
    )
    session.add(row)
    try:
        await session.flush()
    except Exception:
        # The scheduler side effect happened but bookkeeping did not.  Reap the
        # exact Ticket-owned job before surfacing the database failure.
        from zevo.engine.run.remote_jobs import _slurm_job_kill_command
        if controller_meta.get("allocation_owner_row_id"):
            from zevo.engine.run.gpu_controller import upload_text_command
            await _ssh(info, upload_text_command(
                str(controller_meta["controller_directory"]) + "/cancel/" + heartbeat_id, "cancel",
            ))
        else:
            await _ssh(info, _slurm_job_kill_command(job_id, ticket.id))
        raise
    return row


def _slurm_job_was_submitted_by(
    row: InfraInstance | None, heartbeat_id: str,
) -> bool:
    """Preserve even a quick terminal job if this submit activation owns it."""
    return bool(
        row is not None
        and row.instance_id
        and str((row.meta or {}).get("submission_heartbeat_id") or "") == heartbeat_id
    )


def _return_slurm_collect_to_watcher(row, *, heartbeat_id):
    """Rearm collection without changing the original submission's identity."""
    meta = dict(row.meta or {})
    meta.pop("collect_wakeup_queued", None)
    meta["watcher_handoff_heartbeat_id"] = heartbeat_id
    row.meta = meta
    state = str(meta.get("scheduler_state") or "PENDING").strip().upper()
    return state.split()[0].rstrip("+") if state else "PENDING"


def _commit_slurm_submission(
    row: InfraInstance, *, heartbeat_id: str,
    stdout_path: str, stderr_path: str,
) -> str:
    """Hand one validated finite job from the submit activation to watcher.

    Registering a JOBID is not enough: it can happen while the Agent is still
    writing its typed Result and the runner is still validating the local
    config/script contract. The watcher must not change Ticket ownership in
    that interval. This marker is written only after those checks passed (or
    after the runner deliberately preserved an already-submitted live job).
    """
    meta = dict(row.meta or {})
    meta["submission_committed"] = True
    meta["submission_heartbeat_id"] = heartbeat_id
    meta["submission_committed_at"] = datetime.now(timezone.utc).isoformat()
    # The engine owns the log paths just as it owns the watcher handoff.  They
    # are resolved only after Slurm returns the concrete JOBID, so every retry
    # keeps separate stdout/stderr and the watcher follows the exact active job.
    meta["log_path"] = stdout_path.replace("%j", row.instance_id)
    meta["stderr_path"] = stderr_path.replace("%j", row.instance_id)
    row.meta = meta
    state = str(meta.get("scheduler_state") or "PENDING").strip().upper()
    return state.split()[0].rstrip("+") if state else "PENDING"


async def _add_slurm_stage_message_once(
    session: AsyncSession,
    *,
    ticket: Ticket,
    job: InfraInstance,
    prefix: str,
    body: str,
) -> None:
    """Publish one engine-owned lifecycle message per JOBID and state."""
    recent = (await session.execute(
        select(TicketMessage)
        .where(TicketMessage.ticket_id == ticket.id)
        .order_by(TicketMessage.created_at.desc())
        .limit(30)
    )).scalars().all()
    wanted = prefix.lower() + ":"
    if any(
        message.body.lstrip().lower().startswith(wanted)
        and job.instance_id in message.body
        for message in recent
    ):
        return
    session.add(TicketMessage(
        ticket_id=ticket.id,
        author="system",
        body=body,
    ))

async def _apply_ticket_failure_policy(
    session: AsyncSession,
    ticket: Ticket,
    *,
    error_message: str,
    cancelled: bool = False,
    result: BaseModel | None = None,
    origin: FailureOrigin = "agent_execution",
    boundary: FailureBoundary | None = None,
    can_diagnose: bool = True,
    inp: BaseModel | None = None,
    heartbeat_id: str = "",
) -> bool:
    """Set the Ticket's failure/repair state; return True when reactivation is due."""
    recovery = getattr(result, "failure_recovery", None)
    disposition = classify_failure(
        error_message, agent_id=ticket.agent_id, cancelled=cancelled, recovery=recovery,
        boundary=boundary, can_diagnose=can_diagnose,
    )
    if cancelled:
        ticket.repair_attempts = int(ticket.repair_attempts or 0)
        ticket.repair_route = "terminal"
        return False
    if boundary is None:
        from zevo.engine.run.cloud_capacity import handle_failure
        capacity_wait = await handle_failure(session, ticket, inp, heartbeat_id)
        if capacity_wait is not None:
            return capacity_wait
    context = FailureContext(origin, error_message[:6000], boundary)
    session.add(TicketNotice(
        ticket_id=ticket.id, code="failure.context", severity="error",
        body=json.dumps({"origin": context.origin, "message": context.message,
                         "boundary": context.boundary, "policy_route": disposition.route,
                         "code": disposition.code,
                         "recovery": recovery.model_dump() if recovery is not None else None}),
    ))
    if recovery is not None:
        session.add(TicketNotice(
            ticket_id=ticket.id, code="failure.recovery_route", severity="info",
            body=json.dumps({"route": disposition.route, "code": disposition.code,
                             "reason": disposition.reason, "request": recovery.model_dump()}),
        ))
    if disposition.route == "self":
        from zevo.engine.run.repair_progress import repeated_without_progress
        if await repeated_without_progress(
            session, ticket, error_message,
            result_output=result.model_dump() if result is not None else None,
        ):
            ticket.status = "failed"
            ticket.repair_route = (
                "terminal"
                if ticket.lane == "held_out_test" or ticket.agent_id == "orchestrator"
                else "orchestrator"
            )
            ticket.error_message = f"Repair stopped after {MAX_UNCHANGED_FAILURES} unchanged failures: " + error_message[:1800]
            ticket.summary = f"Repair stopped: no new execution or changed artifacts across {MAX_UNCHANGED_FAILURES} failures"
            return False
    if (
        disposition.route == "self"
        and int(ticket.repair_attempts or 0) < MAX_REPAIR_ATTEMPTS
    ):
        replacement = None
        if getattr(result, "execution_retry_action", "") == "replace_resource":
            from zevo.engine.run.resource_recovery import replacement_target
            try:
                replacement = await replacement_target(session, ticket, inp)
            except (OSError, ValueError) as exc:
                # A proposal with no current resource identity must not loop as
                # another specialist repair or release unrelated compute.
                ticket.status = "failed"
                ticket.repair_route = "terminal" if ticket.lane == "held_out_test" or ticket.agent_id == "orchestrator" else "orchestrator"
                session.add(TicketNotice(ticket_id=ticket.id, code="resource.replacement_rejected",
                    severity="error", body=str(exc)))
                return False
        ticket.repair_attempts = int(ticket.repair_attempts or 0) + 1
        ticket.repair_route = "self"
        ticket.status = "repairing"
        session.add(TicketMessage(
            ticket_id=ticket.id,
            author="system",
            body=repair_instruction(
                agent_id=ticket.agent_id,
                attempt=int(ticket.repair_attempts),
                error_message=error_message, origin=origin,
            ),
        ))
        if replacement is not None:
            from zevo.engine.run.resource_recovery import request_replacement
            execution, owner = replacement
            if execution is not None:
                record_execution_repair(execution, action="replace_resource",
                    reason=result.execution_retry_reason, heartbeat_id=heartbeat_id)
            await request_replacement(session, ticket, execution, owner=owner,
                                      reason=result.execution_retry_reason)
        return True
    from zevo.engine.run.reviewed_recovery import wait_for_review
    if disposition.route == "orchestrator" and await wait_for_review(session, ticket, recovery, heartbeat_id):
        return False
    ticket.status = "failed"
    ticket.repair_route = (
        ("terminal" if ticket.lane == "held_out_test" or ticket.agent_id == "orchestrator" else "orchestrator")
        if disposition.route == "self"
        and int(ticket.repair_attempts or 0) >= MAX_REPAIR_ATTEMPTS
        else disposition.route
    )
    # Held-out diagnostics must never be handed to the optimization supervisor.
    if ticket.lane == "held_out_test" and ticket.repair_route == "orchestrator":
        ticket.repair_route = "terminal"
    return False


async def _queue_ticket_repair(session: AsyncSession, tk: Ticket) -> None:
    from zevo.engine.run.supervisor_handoff import waiting
    if await waiting(session, tk):
        await session.commit()
        return
    from zevo.engine.run.resource_recovery import KEY, request_replacement
    run = await session.get(Run, tk.run_id)
    from zevo.engine.run.cloud_capacity import next_attempt
    due = next_attempt(run, tk.id) if run else None
    if due and due > datetime.now(timezone.utc):
        from zevo.engine.run.wakeup import queue_wakeup
        await queue_wakeup(session, agent_id=tk.agent_id, ticket_id=tk.id,
            source="retry", reason=tk.summary,
            payload={"repair_attempt": tk.repair_attempts})
        wake = await session.scalar(select(AgentWakeupRequest).where(
            AgentWakeupRequest.ticket_id == tk.id, AgentWakeupRequest.status == "queued"))
        if wake is not None:
            wake.scheduled_for = due
            await session.commit()
        return
    recovery = (run.lifecycle or {}).get(KEY, {}).get(tk.id, {}) if run else {}
    if recovery and recovery.get("phase") != "resumed":
        # The durable recovery reconciler owns the next action, including
        # first-submit failures that have an owner but no execution row yet.
        await session.commit()
        return
    row = await _latest_slurm_resource_request(session, tk)
    if row and (row.meta or {}).get("execution_repair", {}).get("action") == "replace_resource":
        await request_replacement(session, tk, row)
        await session.commit()
        return
    # Repair remains inside the same Ticket and must not wake the
    # Orchestrator between attempts. The new activation sees the exact
    # system repair message above plus every existing artifact in work_dir.
    # Reap an orphaned remote process before starting the next activation;
    # otherwise a failed local Agent/SSH session could leave the old
    # trainer consuming the same GPU beside its repair attempt.
    try:
        from zevo.engine.run.remote_jobs import cancel_ticket_remote_job
        cleanup = await cancel_ticket_remote_job(session, tk, preserve_allocation=True)
        if cleanup.get("attempted") and not cleanup.get("ok"):
            tk.status = "failed"
            tk.error_message = "Repair could not confirm old worker termination; GPU retained for cleanup"
            tk.repair_route = "terminal" if tk.lane == "held_out_test" or tk.agent_id == "orchestrator" else "orchestrator"
            await session.commit()
            await _maybe_wake_supervisor(session, tk)
            return
    except Exception as exc:
        tk.status = "failed"
        tk.error_message = f"Repair process cleanup failed: {exc}"
        tk.repair_route = "terminal" if tk.lane == "held_out_test" or tk.agent_id == "orchestrator" else "orchestrator"
        await session.commit()
        await _maybe_wake_supervisor(session, tk)
        return
    from zevo.engine.run.wakeup import queue_wakeup
    await queue_wakeup(
        session,
        agent_id=tk.agent_id,
        ticket_id=tk.id,
        source="retry",
        trigger_detail=f"repair_{int(tk.repair_attempts or 0)}",
        reason=(
            f"automatic self-repair {int(tk.repair_attempts or 0)}/"
            f"{MAX_REPAIR_ATTEMPTS}: {tk.error_message[:500]}"
        ),
        payload={"repair_attempt": int(tk.repair_attempts or 0)},
    )


class StoredPayloadValidationError(ValueError):
    """A ticket's STORED typed payload failed schema validation before the
    agent ran.

    Deterministic, not transient: re-draining the identical payload fails
    identically, so it requires a corrected work order. Raised so the daemon
    records this wakeup failed with the stable payload-validation signature.
    """


async def _escalate_stored_payload_validation_failure(
    session: AsyncSession, tk: Ticket, run: Run, exc: Exception,
) -> None:
    """Reject the work order once and hand it to its owner for correction."""
    from zevo.engine.run.input_validation import report_input_failure
    detail = " ".join(str(exc).split())[:1500]
    note = (
        f"{PAYLOAD_VALIDATION_FAILURE_SIGNATURE}: the ticket's stored typed "
        f"payload failed validation before the agent ran: {detail}"
    )
    await report_input_failure(session, tk, run, note)
    raise StoredPayloadValidationError(note) from exc


def resumable_stage_interruption(ticket, row) -> bool:
    """Allow unchanged workloads after allocation loss, within repair limits."""
    if row is None or ticket.agent_id not in {"data", "train", "inference", "evaluation", "registry"}:
        return False
    meta = row.meta or {}
    state = str(meta.get("scheduler_state") or "").upper().split("+")[0].split(" ")[0]
    code = str(meta.get("scheduler_exit_code") or "").split(":")[0]
    return state in {"TIMEOUT", "PREEMPTED", "NODE_FAIL", "BOOT_FAIL", "DEADLINE", "REVOKED"} or (state == "FAILED" and code == "75")


async def _activate_failed_workload_repair(session: AsyncSession, ticket: Ticket) -> bool:
    """Hand a failed external job directly to one bounded repair activation."""
    if ticket.status in TERMINAL_TICKET_STATUSES:
        return False
    row = await _latest_slurm_resource_request(session, ticket)
    if row is None:
        return True
    meta = dict(row.meta or {})
    if meta.get("superseded_by_instruction_id"):
        return False
    state = str(meta.get("scheduler_state") or "").upper().split("+")[0].split(" ")[0]
    if state not in _SLURM_TERMINAL_STATES or state == "COMPLETED":
        return True
    from zevo.engine.run.stage_continuation import expired, queue_continuation
    if expired(ticket, row) and "repair_activation_authorized" not in meta:
        if ticket.agent_id == "train":
            # Collect must verify the full trainer state before authorizing
            # another submission. Expiry itself is not a repair attempt.
            return True
        await queue_continuation(session, ticket, row)
        await session.commit()
        return False
    if "repair_activation_authorized" in meta:
        return bool(meta["repair_activation_authorized"])
    error = (
        f"External workload {row.instance_id} ended {state}: "
        f"{meta.get('scheduler_reason') or row.release_reason or ''}. "
        f"Inspect stdout {meta.get('log_path', '')} and stderr {meta.get('stderr_path', '')}."
    )
    previous = (await session.scalars(select(HeartbeatRun).where(
        HeartbeatRun.ticket_id == ticket.id,
    ).order_by(HeartbeatRun.started_at.desc()).limit(1))).first()
    recovery = None
    if resumable_stage_interruption(ticket, row):
        from zevo.contracts._base import AgentResult
        from zevo.contracts.failure import FailureRecovery
        recovery = AgentResult(ticket_id=ticket.id, status="failed", error_message=error, notes="", failure_recovery=FailureRecovery(
            scope="current_task", reason="Engine-confirmed workload interruption",
            evidence=[f"Registered execution {row.id}: {state}"],
            next_action="Resume this Ticket on usable compute, reusing verified checkpoints and receipts.",
        ))
        record_execution_repair(row, action="resubmit", reason=error, heartbeat_id="")
    allowed = await _apply_ticket_failure_policy(
        session, ticket, error_message=error, origin="external_workload", result=recovery,
        can_diagnose=previous is None or previous.driver not in {"evaluation_runner", "holdout_data_runner"},
    )
    ticket.error_message = error[:2000]
    ticket.summary = (
        f"Repairing failed workload {row.instance_id}"
        if allowed else f"Workload {row.instance_id} failed; {ticket.repair_route} action required"
    )
    row.meta = {**row.meta, "repair_activation_authorized": allowed}
    await session.commit()
    return allowed


@track_activation_failures
async def run_ticket(
    session: AsyncSession,
    *,
    ticket_id: str,
    work_dir_root: str = "",
    driver_name: str = "",
    model_override: str = "",
    activation_source: str = "",
    activation_reason: str = "",
    activation_payload: dict[str, Any] | None = None,
    wakeup_id: str = "",
) -> Ticket:
    """Run one ticket through the appropriate Driver. Persists everything."""
    tk = (
        await session.execute(select(Ticket).where(Ticket.id == ticket_id))
    ).scalar_one()
    run = (await session.execute(select(Run).where(Run.id == tk.run_id))).scalar_one()
    # Run-terminal guard. A wakeup can outlive its run: reconciler-queued
    # supervisor wakeups don't flip the ticket status, and cancel_run/delete_run
    # mark the run terminal without clearing queued wakeups. Draining such a
    # wakeup would run a full orchestrator LLM heartbeat against a cancelled/
    # finished run — burning tokens and producing confusing post-terminal
    # activity (the pipeline can't advance because children re-check run status,
    # but the heartbeat still executes). The run is over; there is nothing to do.
    if run.status in TERMINAL_RUN_STATUSES:
        return tk
    from zevo.engine.run.lifecycle import finalization, finalization_allows
    if run.cancel_requested_at is not None:
        return tk
    from zevo.engine.run.remeasurement import pending, inference_waits_for_revision, active_revision, batches
    expected_revision = str((activation_payload or {}).get("measurement_revision") or "")
    attempt_revision = (active_revision(run, tk.id)
                        if tk.agent_id in {"inference", "evaluation"} else "")
    if expected_revision and expected_revision != attempt_revision:
        batch = next((b for b in batches(run) if b["id"] == expected_revision), None)
        if batch and batch["status"] not in {"running", "paused"}:
            return tk  # Delayed wake for a settled revision must not launch newer work.
        from zevo.engine.run.wakeup import WakeupDeferred
        raise WakeupDeferred("measurement_revision_unavailable")
    if activation_reason == "token budget cohort remeasurement" and not attempt_revision:
        from zevo.engine.run.wakeup import WakeupDeferred
        raise WakeupDeferred("measurement_revision_unavailable")
    tk._measurement_revision = expected_revision or attempt_revision
    if inference_waits_for_revision(run, tk):
        from zevo.engine.run.wakeup import WakeupDeferred
        raise WakeupDeferred("inference_measurement_revision_pending")
    if pending(run, "optimization") and tk.agent_id in {"orchestrator", "train"}:
        if wakeup_id and tk.agent_id == "orchestrator":
            from zevo.engine.run.wakeup import WakeupDeferred
            raise WakeupDeferred("measurement_revision_pending")
        return tk  # the complete cohort, not a partial score, releases the loop
    if finalization(run) and not finalization_allows(tk.agent_id, tk.lane):
        tk.status = "cancelled"
        tk.error_message = "Run is finalizing; new optimization work is disabled"
        await session.commit()
        return tk
    from zevo.engine.run.cloud_capacity import next_attempt
    capacity_due = next_attempt(run, tk.id)
    if capacity_due and capacity_due > datetime.now(timezone.utc):
        from zevo.engine.run.wakeup import WakeupDeferred
        raise WakeupDeferred("cloud_capacity_backoff")
    from zevo.engine.run.supervisor_handoff import waiting as waiting_for_supervisor
    if await waiting_for_supervisor(session, tk):
        from zevo.engine.run.wakeup import WakeupDeferred
        raise WakeupDeferred("supervisor_decision_pending")
    from zevo.engine.run.reviewed_recovery import waiting_for_review
    if waiting_for_review(tk):
        return tk  # Only a reviewed repair can release this dependency/configuration wait.
    activation_payload = dict(activation_payload or {})
    from zevo.engine.run.resource_recovery import KEY as resource_handoffs_key
    handoff = (run.lifecycle or {}).get(resource_handoffs_key, {}).get(tk.id, {})
    if handoff.get("kind") == "continuation" and handoff.get("phase") != "resumed":
        return tk  # The engine owns retirement; stale wakeups cannot start Train early.
    if activation_payload.get("continuation_resource_id"):
        from zevo.engine.run.stage_continuation import authorized as continuation_authorized
        previous = await _latest_slurm_resource_request(session, tk)
        if (previous is None or previous.id != activation_payload["continuation_resource_id"]
            or not continuation_authorized(tk, previous)):
            return tk  # A delayed continuation cannot resume a newer execution.
    from zevo.engine.run.stage_queue import preparation_already_queued
    if await preparation_already_queued(session, run, tk, activation_payload):
        return tk
    if await _automatic_wakeup_waits_for_slurm(session, tk, activation_source):
        return tk  # The watcher, not an old reminder, owns the live workload.
    if tk.agent_id == "train":
        if any(f.get("train_ticket_id") == tk.id and not f.get("resolved")
               for f in (run.lifecycle or {}).get("adaptive_checkpoint_failures", {}).values()):
            return tk  # Handoff repair must pass verification before any Train activation.
        checkpoints = [stage for stage in (run.lifecycle or {}).get("adaptive_checkpoints", {}).values()
                       if stage["request"]["ticket_id"] == tk.id]
        if any(not stage.get("resume_queued") for stage in checkpoints):
            return tk  # Validation owns execution; stale Train wakes cannot collect/resume it.
    # Activation-local control, never an Agent-authored Ticket payload field.
    tk._restart_instruction_id = (
        str(activation_payload.get("run_instruction_id") or "")
        if activation_payload.get("instruction_action") == "restart_activation" else ""
    )
    if activation_source in {"slurm_watcher", "workload_watcher"}:
        from zevo.engine.run.remeasurement import restarts_workload
        previous_job = await _latest_slurm_resource_request(session, tk)
        if previous_job is not None and restarts_workload(run, tk.id, previous_job.id):
            return tk  # A delayed collect for the prior measurement is not this attempt.
        if not await _slurm_watcher_job_is_current(
            session, tk, activation_payload,
        ):
            # Watcher activations are immutable JOBID events. A repair or
            # continuation may have installed a newer row before this queued
            # event obtains the Ticket lock; never reinterpret the old wake as
            # Collect for the new job.
            return tk
    if activation_source in {"slurm_watcher", "workload_watcher"}:
        if not await _activate_failed_workload_repair(session, tk):
            if tk.status not in {"queued", "waiting_external"}:
                await _maybe_wake_supervisor(session, tk)
            return tk

    # Background transcript and progress writers need independent sessions, but
    # they must use the SAME database binding as the caller. This keeps manual
    # runs and isolated test databases from leaking writes into the process-wide
    # default database.
    BackgroundSession = async_sessionmaker(session.bind, expire_on_commit=False)

    # Resolve the Ticket envelope's role-addressed inputs against WorkProducts.
    # If an upstream Ticket failed without producing a WorkProduct, the
    # resolver raises ValueError with a clear message. Don't let that
    # leave the Ticket stuck in `queued` forever (= silent stall, next
    # wakeup retries the same broken state). Mark the ticket FAILED
    # immediately so the orchestrator sees a terminal status and can
    # decide whether to retry the upstream or mark the run failed.
    try:
        from zevo.engine.run.resource_recovery import current_device_binding
        binding_inputs = await current_device_binding(session, run, dict(tk.inputs or {}))
        if tk.agent_id == "train":
            # Validation metadata comes from the Run's engine-owned suite,
            # not caller-supplied artifact bindings (including legacy ones).
            binding_inputs = {k: v for k, v in binding_inputs.items()
                              if k != "validation_dataset" and
                              v.get("artifact_role") not in {
                                  "validation_dataset", "validation_source",
                                  "scoring_questions", "sample_submission",
                              }}
        resolved_inputs = await resolve_input_bindings(
            session, run_id=tk.run_id, inputs=binding_inputs
        )
    except ValueError as binding_err:
        from zevo.engine.run.input_validation import report_input_failure
        await report_input_failure(session, tk, run, f"inputs unresolvable: {binding_err}")
        raise
    tk.inputs = resolved_inputs
    resolved_payload = _resolve_heldout_payload_assets(tk, tk.payload or {})

    # Per-ticket work dir, ARCHIVED UNDER THE RUN so each run's artifacts are
    # grouped: <work_dir_root>/<run-id>/<ticket-id>/ . Standalone tickets (no
    # run) go under a "standalone" bucket. The per-heartbeat stdout logs land in
    # <run-id>/_logs so they're archived with the run too.
    # Empty = the standard root. Resolved here rather than baked into the
    # signature, so a container and a host checkout each get a path that
    # exists (see zevo.paths).
    work_dir_root = work_dir_root or paths_work_dir_root()
    run_dir = Path(work_dir_root) / (tk.run_id or "standalone")
    from zevo.engine.run.remeasurement import attempt_work_dir
    work_dir = attempt_work_dir(run, tk.id, str(run_dir / tk.id))
    Path(work_dir).mkdir(parents=True, exist_ok=True)
    if tk.agent_id in {"infrastructure", "inference", "train"}:
        env_source = REPO_ROOT / "playbook" / "runners" / "remote_env.sh"
        if not env_source.is_file():
            raise ValueError(f"system remote environment helper is missing: {env_source}")
        shutil.copyfile(env_source, Path(work_dir) / "zevo_remote_env.sh")
    if tk.agent_id == "infrastructure":
        health_source = REPO_ROOT / "playbook" / "runners" / "gpu_health.py"
        if not health_source.is_file():
            raise ValueError(f"system GPU health helper is missing: {health_source}")
        shutil.copyfile(health_source, Path(work_dir) / "zevo_gpu_health.py")
        acquire_source = REPO_ROOT / "playbook" / "runners" / "cloud_acquire.py"
        if not acquire_source.is_file():
            raise ValueError(f"system cloud acquisition helper is missing: {acquire_source}")
        shutil.copyfile(acquire_source, Path(work_dir) / "zevo_cloud_acquire.py")
    if tk.agent_id == "train":
        shutil.copyfile(REPO_ROOT / "playbook" / "runners" / "training_response.py",
                        Path(work_dir) / "zevo_training_response.py")
        shutil.copyfile(REPO_ROOT / "playbook" / "runners" / "checkpoint_state.py",
                        Path(work_dir) / "zevo_checkpoint_state.py")
        shutil.copyfile(REPO_ROOT / "playbook" / "runners" / "adaptive_training.py",
                        Path(work_dir) / "zevo_adaptive_training.py")
        telemetry_source = REPO_ROOT / "playbook" / "runners" / "train_telemetry.py"
        if not telemetry_source.is_file():
            raise ValueError(f"system training telemetry helper is missing: {telemetry_source}")
        shutil.copyfile(
            telemetry_source,
            Path(work_dir) / "zevo_train_telemetry.py",
        )
        checkpoint_source = REPO_ROOT / "playbook" / "runners" / "train_checkpoint.py"
        if not checkpoint_source.is_file():
            raise ValueError(
                f"system training checkpoint helper is missing: {checkpoint_source}"
            )
        shutil.copyfile(
            checkpoint_source,
            Path(work_dir) / "zevo_train_checkpoint.py",
        )
    if tk.agent_id == "inference":
        memory_source = REPO_ROOT / "playbook" / "runners" / "inference_memory.py"
        if not memory_source.is_file():
            raise ValueError(
                f"system inference memory helper is missing: {memory_source}"
            )
        shutil.copyfile(
            memory_source,
            Path(work_dir) / "zevo_inference_memory.py",
        )
        option_scoring_source = (
            REPO_ROOT / "playbook" / "runners" / "option_scoring.py"
        )
        if not option_scoring_source.is_file():
            raise ValueError(
                f"system option-scoring helper is missing: {option_scoring_source}"
            )
        shutil.copyfile(
            option_scoring_source,
            Path(work_dir) / "zevo_option_scoring.py",
        )
        calibration_source = REPO_ROOT / "src" / "zevo" / "contracts" / "length_calibration.py"
        shutil.copyfile(calibration_source, Path(work_dir) / "zevo_length_calibration.py")
        parallel_source = REPO_ROOT / "playbook" / "runners" / "parallel_inference.py"
        if not parallel_source.is_file():
            raise ValueError(f"system parallel inference helper is missing: {parallel_source}")
        shutil.copyfile(parallel_source, Path(work_dir) / "zevo_parallel_inference.py")
    log_dir = str(run_dir / "_logs")

    is_evaluation_runner = tk.agent_id == "evaluation"
    is_holdout_data_runner = tk.agent_id == "data" and tk.lane == "held_out_test"
    is_system_runner = is_evaluation_runner or is_holdout_data_runner

    # Ticket input format selects the matching invocation contract. Run.mode is
    # a separate, run-level axis.
    blueprint = (
        AgentBlueprint(
            id="evaluation",
            name="Evaluation Runner",
            title="Quality Evaluator",
            reports_to="system",
            default_driver="evaluation_runner",
            default_model="no-llm",
            output_schema=EvaluationResult,
            tools=[],
            instructions="",
            identity_path=REPO_ROOT / "playbook" / "runners" / "evaluation.md",
        )
        if is_evaluation_runner
        else AgentBlueprint(
            id="data",
            name="Held-out Data Runner",
            title="Private Test Data Preparer",
            reports_to="system",
            default_driver="holdout_data_runner",
            default_model="no-llm",
            output_schema=DataResult,
            tools=[],
            instructions="",
            identity_path=REPO_ROOT / "playbook" / "agents" / "data" / "identity.md",
        )
        if is_holdout_data_runner
        else load_agent(tk.agent_id, input_format=tk.input_format)
    )
    specialist_context = (
        {} if is_system_runner
        else await _build_specialist_context(
            session, run=run, ticket=tk, payload=resolved_payload,
        )
    )
    # Building the per-agent typed input enforces the same schema contract as
    # validate_stored_payload -- this is the typed-payload validation that runs
    # BEFORE the agent executes. A ValidationError here means the ticket's stored
    # payload (or a resolved typed input) is malformed: deterministic, not
    # transient. Left to propagate it would leave the ticket `queued` and the
    # cron would re-drive the identical payload forever. Escalate + bound it.
    #
    # The same holds for every ValueError the builders raise on purpose: a
    # device_info whose cloud instance or GPU lease has been released, a stage
    # whose provider differs from Infrastructure's, an unresolvable GPU plan.
    # Nothing about re-driving the identical ticket changes those answers.
    # Smoke run 83f87bfa's held-out Inference failed its wake with "cloud
    # instance has been released" every five minutes, seven times, with the
    # ticket still `queued`, until it was cancelled by hand. pydantic's
    # ValidationError is itself a ValueError, so one clause covers both.
    try:
        inp = await _build_input(
            agent_id=tk.agent_id,
            ticket=tk,
            payload=resolved_payload,
            inputs=resolved_inputs,
            work_dir=work_dir,
            generation_backend=run.generation_backend,
            run=run,
            session=session,
            specialist_context=specialist_context,
            activation_payload=activation_payload,
            activation_source=activation_source,
            activation_reason=activation_reason,
        )
        progress_notice = (await session.execute(select(TicketNotice).where(
            TicketNotice.ticket_id == tk.id, TicketNotice.code == "repair.progress",
        ).order_by(TicketNotice.created_at.desc()).limit(1))).scalar_one_or_none()
        try:
            unchanged_count = int(json.loads(progress_notice.body).get("count", 0)) if progress_notice else 0
        except (ValueError, TypeError):
            unchanged_count = 0
        phase = getattr(getattr(inp, "slurm_job", None), "phase", "")
        boundary = (
            "one_decision" if tk.agent_id == "orchestrator" else
            "execution_or_submission" if tk.agent_id == "registry" and phase == "submit" else
            "submission" if getattr(getattr(inp, "slurm_job", None), "enabled", False) and phase == "submit" else
            "collection" if getattr(getattr(inp, "slurm_job", None), "enabled", False) and phase == "collect" else
            "execution"
        )
        from zevo.engine.method.branch import method_selection_owner
        contract = {
            "completion_boundary": boundary,
            "agent": tk.agent_id,
            "method_selection_owner": method_selection_owner(
                agent_id=tk.agent_id, input_format=tk.input_format, run_mode=run.mode,
                selected_method=get_selected_training_method(inp),
                active_method=str(getattr(inp, "active_training_method", "") or ""),
            ),
            "operation": getattr(inp, "operation", ""),
            "phase": phase,
            "gpu_allocation_mode": run.gpu_allocation_mode or "per_stage",
            "gpu_provider": run.gpu_provider,
            "repair_route": tk.repair_route or "",
            "repair_attempts_used": int(tk.repair_attempts or 0),
            "repair_attempts_remaining": max(0, MAX_REPAIR_ATTEMPTS - int(tk.repair_attempts or 0)),
            "unchanged_failure_count": unchanged_count,
            "unchanged_failure_limit": MAX_UNCHANGED_FAILURES,
            "payload_validation_failure_limit": 1,
        }
        if tk.agent_id == "train":
            prior = await _latest_slurm_resource_request(session, tk)
            approval = dict((prior.meta or {}).get("training_configuration_approval") or {}) if prior else {}
            if approval.get("released") and execution_retry_authorized(prior.meta or {}):
                contract["training_configuration_approval"] = {
                    key: value for key, value in approval.items()
                    if key not in {"original_configuration", "proposed_configuration"}
                }
        if tk.agent_id == "data" and getattr(inp, "operation", "") == "prepare_run_data":
            contract["data_plane"] = "remote" if getattr(inp, "device_info_path", "") else "local"
        contract["memory_environment"] = memory_environment(run, tk, inp)
        if "activation_contract" in type(inp).model_fields:
            inp = inp.model_copy(update={"activation_contract": contract})
        inp = _stage_gpu_runtime_helper(inp, work_dir)
        if isinstance(inp, InferenceTaskInput):
            from zevo.engine.run.inference_launch import prepare_launch
            inp = await prepare_launch(session, run, tk, inp)
    except ValueError as payload_err:
        # The session may be mid-statement from the failed build; clear it so the
        # escalation writes commit cleanly.
        await session.rollback()
        await session.refresh(tk)
        await session.refresh(run)
        await _escalate_stored_payload_validation_failure(
            session, tk, run, payload_err
        )

    # Provider sessions are not durable state.  Inject only the bounded lessons
    # that belong to this Run, Agent, lane, and current semantic identity.
    # Environment-dependent lessons additionally match observed runtime conditions;
    # a new Run always begins with an empty context.
    if hasattr(inp, "memory") and not is_system_runner:
        inp = inp.model_copy(update={
            "memory": await load_memory_context(
                session,
                run=run,
                ticket=tk,
                current_applicability=applicability_for(run, tk),
                current_environment=memory_environment(run, tk, inp),
            ),
        })

    # Driver + model resolution priority:
    #   1. explicit driver_name / model_override args (agent run --driver X)
    #   2. live Agent DB row (mutable via PATCH /agents/{id} + the UI
    #      Configuration card)
    #   3. identity.md frontmatter (the ship default; what `seed-agents`
    #      pulls into the DB on first install)
    from zevo.db import Agent as _AgentRow
    db_agent = (await session.execute(
        select(_AgentRow).where(_AgentRow.id == tk.agent_id)
    )).scalar_one_or_none()
    if is_system_runner and tk.input_format != "typed":
        raise ValueError(
            "evaluation is a deterministic system stage and accepts typed tickets only"
        )
    # Evaluation is deliberately not configurable through LLM Agent settings. It
    # must never drift back to an LLM provider because a stale DB override or a
    # command-line model override survived an upgrade.
    effective_driver = (
        "evaluation_runner"
        if is_evaluation_runner
        else "holdout_data_runner"
        if is_holdout_data_runner
        else driver_name
        or (db_agent.default_driver if db_agent else "")
        or blueprint.default_driver
    )
    effective_model = (
        "no-llm"
        if is_system_runner
        else model_override
        or (db_agent.default_model if db_agent else "")
        or blueprint.default_model
    )
    # Per-agent terminal choice (Agent Config page toggle): 'none' | 'openshell'.
    # OpenShell is a claude_cli capability.  Reject an impossible stored/global
    # combination instead of silently claiming that an unsandboxed run was
    # isolated.
    effective_sandbox = (
        "none" if is_system_runner
        else getattr(db_agent, "sandbox", "none") if db_agent else "none"
    )
    if effective_sandbox == "openshell" \
            and (effective_driver != "claude_cli" or tk.agent_id != "orchestrator"):
        raise ValueError(
            "OpenShell is supported only for the claude_cli orchestrator; "
            f"got agent={tk.agent_id!r}, driver={effective_driver!r}"
        )
    # No fallback model: if neither an explicit override, the agent's DB row,
    # nor its frontmatter sets driver+model, fail loudly instead of guessing.
    missing = [
        field for field, val in (("driver", effective_driver), ("model", effective_model))
        if not (val or "").strip()
    ]
    if missing:
        raise ValueError(
            f"agent {tk.agent_id!r} has no {' and '.join(missing)} set — "
            f"configure it at runtime, e.g. "
            f"`agent set {tk.agent_id} --driver bedrock --model moonshotai.kimi-k2.5`"
        )
    driver: Driver = get_driver(effective_driver)

    # Heartbeat row + stdout log file (per-heartbeat, not per-ticket --
    # repeated heartbeats for the same ticket each get their own file so
    # the transcript history is preserved + the UI can stream the LATEST
    # one independently).
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    hb = HeartbeatRun(
        ticket_id=tk.id,
        agent_id=tk.agent_id,
        driver=driver.name,
        model=effective_model,
        operation=str(getattr(inp, "operation", "") or ""),
        activation_phase="",
        stdout_path="",  # filled below now that hb.id is known
    )
    # If the ticket was already cancelled before the runner picks it up
    # (e.g. user clicked Cancel while the wakeup was still queued), abort
    # immediately instead of overwriting the cancelled status.
    await session.refresh(tk)
    if tk.status == "cancelled":
        return tk
    # What the ticket was BEFORE this activation. Once the status flips to
    # `running` below there is no way back to it, and the handoff at the end
    # needs it: a ticket that had already finished is being LOOKED at, not done,
    # and re-announcing it would restart the pipeline behind it.
    status_at_pickup = tk.status
    slurm_contract = getattr(inp, "slurm_job", None)
    if activation_source == "on_demand" and (
        activation_reason.startswith("run user instruction ")
        or bool(activation_payload.get("run_instruction_id"))
    ):
        # The dashboard keeps instruction decisions in their dedicated panel.
        # This tag lets the Run Timeline omit a steering-only activation while
        # retaining the heartbeat as a complete audit record.
        hb.activation_phase = "instruction"
    elif activation_payload.get("continuation_resource_id") or (
        tk.agent_id == "train" and activation_payload.get("adaptive_resume_request_id")
    ):
        hb.activation_phase = "continue"
    elif (isinstance(slurm_contract, SlurmStageJobContract)
          and slurm_contract.phase == "collect"
          and slurm_contract.scheduler_state in {"TIMEOUT", "DEADLINE"}):
        hb.activation_phase = "continue"
    elif status_at_pickup == "repairing":
        hb.activation_phase = "repair"
    elif isinstance(slurm_contract, SlurmStageJobContract) and slurm_contract.enabled:
        hb.activation_phase = str(slurm_contract.phase or "")

    if isinstance(slurm_contract, SlurmStageJobContract) and slurm_contract.enabled:
        hb.resolved_config = {**(hb.resolved_config or {}),
                              "execution_phase": str(slurm_contract.phase or ""),
                              "execution_transport": slurm_contract.transport}

    if tk.agent_id == "train":
        from zevo.engine.run.adaptive_training import is_training_finalization
        resume = (getattr(inp, "run_context", None) or {}).get("adaptive_resume", {})
        hb.resolved_config = {**(hb.resolved_config or {}), "training_finalization":
            is_training_finalization(run.lifecycle or {}, tk.id, resume.get("request_id"))}

    if tk.agent_id == "inference" and status_at_pickup != "repairing":
        from zevo.engine.run.remeasurement import active_attempt
        attempt = active_attempt(run, tk.id)
        if attempt:
            hb.activation_phase = ("remeasure_collect" if getattr(slurm_contract, "phase", "") == "collect"
                                   else "remeasure")
            hb.resolved_config = {**(hb.resolved_config or {}), "measurement_revision": attempt["revision"]}

    if tk.agent_id == "orchestrator" and hb.activation_phase != "instruction":
        trigger = inp.trigger.model_dump() if isinstance(inp, OrchestratorTaskInput) else None
        if isinstance(trigger, dict):
            hb.resolved_config = {**(hb.resolved_config or {}), "orchestration_trigger": {
                key: str(trigger.get(key) or "") for key in ("type", "ticket_id", "agent_id", "status")}}
        from zevo.engine.run.adaptive_training import activation_validation_context
        previous_context = None
        if status_at_pickup == "repairing":
            previous_heartbeat = (await session.execute(
                select(HeartbeatRun).where(HeartbeatRun.ticket_id == tk.id)
                .order_by(HeartbeatRun.started_at.desc()).limit(1)
            )).scalar_one_or_none()
            if previous_heartbeat:
                previous_context = (previous_heartbeat.resolved_config or {}).get("mid_training")
                previous_trigger = (previous_heartbeat.resolved_config or {}).get("orchestration_trigger")
                if isinstance(previous_trigger, dict):
                    hb.resolved_config = {**(hb.resolved_config or {}), "orchestration_trigger": previous_trigger}
        context = activation_validation_context(run.lifecycle or {}, activation_reason,
                                                activation_payload, previous_context)
        if context:
            hb.resolved_config = {**(hb.resolved_config or {}), "mid_training": context}

    session.add(hb)
    await session.flush()  # populates hb.id without committing
    from zevo.engine.run.wakeup import bind_wakeup_heartbeat
    await bind_wakeup_heartbeat(session, wakeup_id, tk, hb)
    stdout_path = str(Path(log_dir) / f"{tk.id}__{hb.id}.stdout.log")
    hb.stdout_path = stdout_path
    tk.status = "running"
    await session.commit()
    heartbeat_id = hb.id
    session.info[ACTIVATION_KEY] = (ticket_id, heartbeat_id)

    direct_execution = None
    if tk.agent_id in {"train", "inference", "evaluation"} and not (
        isinstance(slurm_contract, SlurmStageJobContract) and slurm_contract.enabled
    ):
        log_name = {"train": "train.log", "inference": "infer.log", "evaluation": "evaluate.log"}[tk.agent_id]
        direct_execution = await register_execution(
            session, execution_id=heartbeat_id, ticket_id=tk.id,
            heartbeat_id=heartbeat_id, runtime_key=f"{run.gpu_provider}:{run.id}",
            log_path=str(Path(work_dir) / log_name),
        )
        await session.commit()

    # Marker -> DB sink
    pending_phase_inserts: list[dict] = []

    # Every row carries the moment its marker was SEEN. The rows are flushed in
    # one batch when the heartbeat ends, so without an explicit ts the column's
    # `server_default=now()` stamped them all with the flush time — every phase
    # of a heartbeat landing on the same instant, which made the timestamps
    # useless for ordering, for locating a phase in the transcript, and for
    # plotting progress over time.
    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _at(emitted: float | None) -> datetime:
        """When the marker was PRINTED, falling back to when we saw it.

        A remote stage's markers all reach us in one instant — the agent waits
        for the job, then reads the whole log at once — so `_now()` stamps every
        row in a minutes-long run with the same time and the order is lost. The
        emitter puts its own clock in the marker; prefer that. Guarded because
        the value crosses a machine boundary: a wrong clock, or a bare integer
        in milliseconds, must not produce a row dated 1970 or 55000 AD.
        """
        if emitted is None:
            return _now()
        try:
            ts = datetime.fromtimestamp(float(emitted), timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            return _now()
        now = _now()
        # A remote clock may drift, but not by a day. Anything further out is
        # not drift, it is a unit or format mistake -- use our own time.
        if abs((now - ts).total_seconds()) > 86400:
            return now
        return ts

    # Replayed markers are deduplicated within the same execution attempt.
    seen_progress: set[tuple] = set()
    progress_by_step: dict[tuple[str, str, int], dict[str, Any]] = {}

    # A heartbeat is one agent activation, but that activation may launch a
    # concrete Trainer process more than once after repairing an implementation
    # failure.  Keep process identity explicit: otherwise step 20 from the
    # restarted process overwrites step 20 from the failed process and leaves a
    # synthetic curve made from two different executions.  The heartbeat UUID
    # is only the fallback for marker producers that do not launch Trainer.
    marker_attempt = {"current": heartbeat_id}
    marker_phase = {"current": ""}
    seen_attempts: set[str] = set()

    def on_attempt(attempt_id: str, emitted: float | None = None, identity: dict | None = None) -> None:
        attempt_id = str(attempt_id or "").strip()
        if not attempt_id:
            return
        marker_attempt["current"] = attempt_id
        if attempt_id in seen_attempts:
            return
        seen_attempts.add(attempt_id)
        pending_phase_inserts.append({
            "attempt_id": attempt_id,
            "event_type": "attempt",
            "phase": marker_phase["current"] or "train",
            "current_step": 0,
            "total_steps": 0,
            "loss": -1.0,
            "extras": identity or {},
            "ts": _at(emitted),
        })

    seen_timed_phases: set[tuple[str, str, float]] = set()

    def on_phase(name: str, emitted: float | None = None) -> None:
        # A live log row is swept again at terminal cleanup. Timestamped phase
        # markers have a stable identity, so drop that replay even when progress
        # rows between phases mean the repeat is not consecutive.
        if emitted is not None:
            try:
                timed_key = (marker_attempt["current"], name, float(emitted))
            except (TypeError, ValueError):
                timed_key = None
            if timed_key is not None:
                if timed_key in seen_timed_phases:
                    return
                seen_timed_phases.add(timed_key)
        # Only consecutive repeats are dropped. An agent legitimately re-reports
        # the same phase as it works (one `reformatting` per file), and phases
        # that alternate (a->b->a) are a real sequence, so a global set would
        # flatten it.
        if (
            pending_phase_inserts
            and pending_phase_inserts[-1].get("event_type") == "phase"
            and pending_phase_inserts[-1].get("attempt_id") == marker_attempt["current"]
            and pending_phase_inserts[-1].get("phase") == name
        ):
            return
        pending_phase_inserts.append({
            "attempt_id": marker_attempt["current"],
            "event_type": "phase",
            "phase": name,
            "current_step": 0,
            "total_steps": 0,
            "loss": -1.0,
            "extras": {},
            "ts": _at(emitted),
        })

    def on_progress(phase: str, data: dict) -> None:
        if not is_workload_progress(
            data, agent_id=tk.agent_id,
        ):
            return
        if tk.agent_id in {"inference", "evaluation"} and (
            data.get("benchmark_id") or data.get("benchmark_index")
            or data.get("benchmark_name")
        ):
            data = canonical_benchmark_marker(data, run.holdout or {}, tk.lane)
        # Per-step HF logs use `loss`; the final summary uses `train_loss` — and
        # some scripts only emit the latter. Prefer a real per-step loss, else
        # fall back to train_loss/eval_loss so the chart still gets the point.
        loss = data.get("loss", -1.0)
        try:
            loss = float(loss)
        except (TypeError, ValueError):
            loss = -1.0
        if loss < 0:
            for alt in ("train_loss", "eval_loss"):
                try:
                    v = float(data.get(alt))
                    if v >= 0:
                        loss = v
                        break
                except (TypeError, ValueError):
                    pass
        attempt_id = str(data.get("attempt_id") or marker_attempt["current"] or heartbeat_id)
        marker_attempt["current"] = attempt_id
        cur = int(data.get("step", data.get("current_step", 0)))
        tot = int(data.get("total", data.get("total_steps", 0)))
        name = data.get("phase") or phase
        benchmark_name = str(data.get("benchmark_name") or "").strip()
        if tk.agent_id in {"inference", "evaluation"}:
            name = benchmark_progress_phase(
                str(name), str(data.get("benchmark_id") or benchmark_name),
            )
        if tk.agent_id == "inference" and benchmark_name:
            benchmark_index = int(data.get("benchmark_index") or 0)
            benchmark_total = int(data.get("benchmark_total") or 0)
            position = (
                f" ({benchmark_index}/{benchmark_total})"
                if benchmark_index > 0 and benchmark_total > 0 else ""
            )
            tk.summary = f"Inference suite · {benchmark_name}{position}"[:1000]
        elif tk.agent_id == "evaluation" and benchmark_name:
            benchmark_index = int(data.get("benchmark_index") or 0)
            benchmark_total = int(data.get("benchmark_total") or 0)
            position = (
                f" ({benchmark_index}/{benchmark_total})"
                if benchmark_index > 0 and benchmark_total > 0 else ""
            )
            tk.summary = f"Evaluation suite · {benchmark_name}{position}"[:1000]
        # Exact-tuple, not just consecutive: a replay re-emits the whole run of
        # steps, so the duplicates are not adjacent to their originals. Training
        # steps carry a distinct loss each, so real progress is never collapsed.
        dedup_payload = {
            key: value for key, value in data.items()
            if key not in {"t"}
        }
        key = (
            attempt_id, name, cur, tot,
            json.dumps(dedup_payload, sort_keys=True, default=str),
        )
        if key in seen_progress:
            return
        seen_progress.add(key)
        step_key = (attempt_id, str(name), cur)
        extras = {k: v for k, v in data.items()
                  if k not in {"attempt_id", "step", "current_step", "total", "total_steps", "t"}}
        existing = progress_by_step.get(step_key)
        if existing is not None:
            existing["total_steps"] = max(int(existing.get("total_steps") or 0), tot)
            if "loss" in data or float(existing.get("loss", -1.0)) < 0:
                existing["loss"] = loss
            existing["extras"] = {**dict(existing.get("extras") or {}), **extras}
            existing["ts"] = max(existing.get("ts") or _at(None), _at(data.get("t")))
            # A trainer commonly reports two records for one step: the training
            # metrics first and eval_loss a few seconds later. The first record
            # may already be in the DB when the second one is merged here. Mark
            # the row dirty so live persistence performs an UPDATE instead of
            # treating the earlier, incomplete version as final.
            existing["_live_revision"] = int(existing.get("_live_revision") or 0) + 1
            existing.pop("_live_persisted", None)
            return
        row = {
            "attempt_id": attempt_id,
            "event_type": "progress",
            "phase": name,
            "current_step": cur,
            "total_steps": tot,
            "loss": loss,
            "extras": extras,
            "ts": _at(data.get("t")),
            "_live_revision": 1,
        }
        progress_by_step[step_key] = row
        pending_phase_inserts.append(row)

    seen_config: set[str] = set()
    config_rows: list[dict] = []

    def on_config(data: dict) -> None:
        # The full resolved hyper-parameter set the script ran with. It is
        # persisted on HeartbeatRun, not disguised as an execution phase.
        cfg = dict(data) if isinstance(data, dict) else {}
        emitted = cfg.pop("t", None)
        # One config per distinct config. A stage reports it once, but the same
        # report reaches us by more than one route — printed to stdout, and again
        # out of the log swept below — and two identical parameter panels are not
        # two facts. Keyed on the content, so a script that genuinely reconfigures
        # mid-run still records the change.
        key = json.dumps(cfg, sort_keys=True, default=str)
        if key in seen_config:
            return
        seen_config.add(key)
        config_rows.append({
            "phase": "__config__", "current_step": 0, "total_steps": 0,
            "loss": -1.0, "extras": cfg,
            "ts": _at(emitted),
        })

    # MarkerStream consumes RAW stdout lines (bare-stdout drivers). The
    # claude driver's stdout is JSON, so its markers arrive as structured events
    # instead — routed to the SAME callbacks from event_sink below. We keep
    # current phase/attempt tracking here but route inserts through event_sink only, so
    # a marker that appears in BOTH places isn't double-counted.

    def feed_marker_event(ev_type: str, payload: dict, execution=None) -> None:
        payload = bind_progress(payload if isinstance(payload, dict) else {}, execution)
        # Ownership identifies the Ticket; the collector supplies execution identity.
        owner = str(payload.pop("owner", "") or "")
        if owner and owner != tk.id:
            return
        if ev_type == "attempt":
            if not is_workload_progress(
                payload,
                agent_id=tk.agent_id,
            ):
                return
            on_attempt(str(payload.get("attempt_id") or ""), payload.get("t"),
                       {k: payload[k] for k in ("execution_id", "execution_purpose") if k in payload})
        elif ev_type == "phase":
            if payload.get("attempt_id") and (execution is not None or tk.agent_id not in {"train", "inference"}):
                marker_attempt["current"] = str(payload["attempt_id"])
            marker_phase["current"] = str(payload.get("phase", ""))
            on_phase(marker_phase["current"], payload.get("t"))
        elif ev_type == "progress":
            on_progress(marker_phase["current"], payload)
        elif ev_type == "config":
            on_config(payload)

    log_fh = open(stdout_path, "w", encoding="utf-8")

    def stdout_sink(text: str) -> None:
        log_fh.write(text)
        log_fh.flush()
        # Raw-stdout drivers carry the same stamped marker protocol as
        # structured drivers. Route both through `feed_marker_event` so owner
        # filtering and persistence are identical. The old empty MarkerStream
        # had no callbacks attached, so it parsed these lines and discarded
        # every attempt/phase/progress/config event.
        for parsed in scan_text(text):
            if parsed is None:
                continue
            kind, payload = parsed
            feed_marker_event(kind, payload)

    # Per-heartbeat structured event collector. Each event gets a fresh
    # `seq` (monotonic across the heartbeat) and:
    #   (a) is published to in-process WS subscribers (if any share the
    #       process) via transcript_bus, AND
    #   (b) is queued for incremental DB persistence by a background
    #       flusher task -- so the backend (which lives in a separate
    #       container) can stream events live by tailing the DB.
    event_queue: asyncio.Queue = asyncio.Queue()
    pending_events: list[dict] = []  # kept for the final terminal commit

    # Provider usage is persisted with every transcript batch, while the
    # heartbeat is still running, so the budget watchdog sees completed turns.
    live_usage = LiveUsage()

    def event_sink(ev: dict) -> None:
        ev_type = str(ev.get("type") or "raw")
        payload = ev.get("payload") or {}
        # __ATTEMPT__/__PHASE__/__PROGRESS__/__CONFIG__ markers (from tool_result or
        # agent stdout) feed the execution_events sink — the ONLY insert path, so
        # nothing is double-counted. They aren't kept as transcript rows.
        if ev_type in ("attempt", "phase", "progress", "config"):
            feed_marker_event(ev_type, payload if isinstance(payload, dict) else {})
            return
        # Accumulate token usage as turns complete. The driver's JSON stream emits
        # one `turn_completed` per assistant turn with a usage subobject.
        if ev_type in ("turn_completed", "turn.completed"):
            usage = payload.get("usage") if isinstance(payload, dict) else None
            if isinstance(usage, dict):
                live_usage.record(payload)
        envelope = transcript_bus.make_event(
            seq=transcript_bus.next_seq(heartbeat_id),
            ev_type=ev_type,
            payload=payload,
        )
        transcript_bus.publish(heartbeat_id, envelope)
        pending_events.append(envelope)
        # Fire-and-forget: queue up for the flusher.
        try:
            event_queue.put_nowait(envelope)
        except Exception as e:
            _warn("event_sink.queue_put", e)

    async def _flush_events_periodically() -> None:
        """Drain event_queue and batch-insert every ~750ms.

        Uses its own session so we never contend with the main runner's
        transaction. Stops when it receives a None sentinel.

        When no real events arrive for ALIVE_INTERVAL_S, emits a
        synthetic 'heartbeat_alive' event so the UI shows a pulse
        instead of going silent during long subprocess executions.
        """
        ALIVE_INTERVAL_S = 30.0   # a meaningful progress pulse every 30s, not spammy noise
        CANCEL_CHECK_S = 3.0
        Session = BackgroundSession
        batch: list[dict] = []
        stopped = False
        steering_paused = False
        last_real_event_time = asyncio.get_event_loop().time()
        # Closure-scoped: each heartbeat gets its own counter so
        # concurrent flushers don't race on a shared function attribute.
        last_cancel_check = 0.0
        try:
            while not stopped:
                try:
                    ev = await asyncio.wait_for(event_queue.get(), timeout=0.75)
                    if ev is None:
                        stopped = True
                    else:
                        batch.append(ev)
                        last_real_event_time = asyncio.get_event_loop().time()
                    # Drain anything else already waiting.
                    while True:
                        try:
                            more = event_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if more is None:
                            stopped = True
                        else:
                            batch.append(more)
                            last_real_event_time = asyncio.get_event_loop().time()
                except asyncio.TimeoutError:
                    pass  # idle tick -- still flush whatever we have

                # Check cancel flag every ~3s. The cancel endpoint (in
                # the backend container) sets ticket.status='cancelled'
                # in the DB; we poll here because the flusher is in the
                # same process as the agent subprocess and can SIGTERM it.
                now = asyncio.get_event_loop().time()
                if not stopped and (now - last_cancel_check) >= CANCEL_CHECK_S:
                    last_cancel_check = now
                    try:
                        from zevo.engine.run import process_registry
                        async with Session() as cs:
                            tk_row = (await cs.execute(
                                select(Ticket).where(Ticket.id == tk.id)
                            )).scalar_one_or_none()
                            activation = await cs.get(HeartbeatRun, heartbeat_id)
                            if activation is not None and (activation.resolved_config or {}).get("resource_recovery_requested"):
                                process_registry.cancel(heartbeat_id)
                                process_registry.cancel(tk.id)
                                stopped = True
                            elif (tk_row is not None and tk_row.status != "cancelled"
                                and activation is not None
                                and activation.superseded_by_instruction_id):
                                process_registry.cancel(heartbeat_id)
                                process_registry.cancel(tk.id)
                                from zevo.engine.run.remote_jobs import cancel_ticket_remote_job
                                await cancel_ticket_remote_job(cs, tk_row, preserve_allocation=True)
                                stopped = True
                            elif tk_row is not None and tk_row.status == "cancelled":
                                # Both keys: a CLI driver registers its own
                                # subprocess under the heartbeat, an in-process
                                # driver registers each shell it runs under the
                                # ticket. Cancelling only the first left the
                                # second running against a released GPU.
                                process_registry.cancel(heartbeat_id)
                                process_registry.cancel(tk.id)
                                # The API performs an eager remote cleanup for
                                # fast feedback. Repeat it only after this
                                # scheduler process has stopped the local
                                # Agent/tool process group: that closes the race
                                # where an SSH command could start a remote
                                # trainer between the API scan and this poll.
                                try:
                                    from zevo.engine.run.remote_jobs import (
                                        cancel_ticket_remote_job,
                                    )
                                    await cancel_ticket_remote_job(cs, tk_row)
                                except Exception as cleanup_exc:
                                    _warn("cancel_remote_cleanup", cleanup_exc)
                                cancel_ev = transcript_bus.make_event(
                                    seq=transcript_bus.next_seq(heartbeat_id),
                                    ev_type="cancelled",
                                    payload={"message": "Cancelled by user"},
                                )
                                transcript_bus.publish(heartbeat_id, cancel_ev)
                                batch.append(cancel_ev)
                                stopped = True
                            elif (
                                tk_row is not None
                                and tk_row.agent_id != "orchestrator"
                                and tk_row.lane == "optimization"
                            ):
                                gate_active = await instruction_gate_active(
                                    cs, tk_row.run_id,
                                )
                                if gate_active and not steering_paused:
                                    # SIGSTOP preserves the activation and any
                                    # in-memory repair context.  A scheduler-owned
                                    # Slurm job is independent and keeps running;
                                    # the Orchestrator may explicitly cancel it if
                                    # the instruction requires that.
                                    process_registry.pause(tk.id)
                                    steering_paused = True
                                    print(
                                        "[runner] instruction gate paused "
                                        f"ticket {tk.id} heartbeat {heartbeat_id[:8]}",
                                        file=sys.stderr, flush=True,
                                    )
                                elif not gate_active and steering_paused:
                                    process_registry.resume(tk.id)
                                    steering_paused = False
                                    print(
                                        "[runner] instruction decision resumed "
                                        f"ticket {tk.id} heartbeat {heartbeat_id[:8]}",
                                        file=sys.stderr, flush=True,
                                    )
                                if steering_paused:
                                    # Do not manufacture periodic "still running"
                                    # events while the instruction panel already
                                    # explains why execution is intentionally idle.
                                    last_real_event_time = now
                    except Exception as e:
                        _warn("flusher.cancel_check", e)

                # Emit a synthetic pulse when the subprocess is silent (e.g. a long
                # blocking training command). Instead of a bare "still running",
                # carry the LATEST progress for this ticket — train/inference (and
                # the 30s monitor loop) post __PROGRESS__ into ExecutionEvent, so the
                # pulse can report "training · step N/M · loss L".
                now = asyncio.get_event_loop().time()
                if (
                    not stopped
                    and not steering_paused
                    and (now - last_real_event_time) >= ALIVE_INTERVAL_S
                ):
                    msg = "Agent is still running…"
                    prog: dict = {}
                    try:
                        async with Session() as ps:
                            # By TIME, not by id: ExecutionEvent.id is a uuid, so
                            # ordering on it returns whichever row happens to sort
                            # highest and never moves — every pulse reported the
                            # same step for the whole of a 20-minute training run.
                            row = (await ps.execute(
                                select(ExecutionEvent)
                                .where(ExecutionEvent.ticket_id == tk.id)
                                .order_by(ExecutionEvent.ts.desc(),
                                          ExecutionEvent.current_step.desc())
                                .limit(1)
                            )).scalar_one_or_none()
                        if row is not None:
                            ph = (row.phase or "").strip()
                            if row.current_step and row.total_steps:
                                pct = f" ({row.current_step * 100 // row.total_steps}%)"
                                loss = f" · loss {row.loss:.4f}" if (row.loss and row.loss > 0) else ""
                                msg = f"{ph or 'running'} · step {row.current_step}/{row.total_steps}{pct}{loss}"
                                prog = {"phase": ph, "step": row.current_step,
                                        "total": row.total_steps, "loss": row.loss}
                            elif ph and ph != "__config__":
                                msg = f"phase: {ph}"
                                prog = {"phase": ph}
                    except Exception as e:
                        _warn("flusher.alive_progress", e)
                    alive_ev = transcript_bus.make_event(
                        seq=transcript_bus.next_seq(heartbeat_id),
                        ev_type="heartbeat_alive",
                        payload={
                            "message": msg,
                            "silent_seconds": round(now - last_real_event_time, 1),
                            **prog,
                        },
                    )
                    transcript_bus.publish(heartbeat_id, alive_ev)
                    batch.append(alive_ev)
                    last_real_event_time = now

                if not batch:
                    continue
                # Persist this batch.
                try:
                    async with Session() as s:
                        for e in batch:
                            ts_raw = e.get("ts")
                            try:
                                ts_dt = datetime.fromisoformat(ts_raw) if isinstance(ts_raw, str) else None
                            except ValueError:
                                ts_dt = None
                            kwargs = {
                                "heartbeat_id": heartbeat_id,
                                "seq": int(e.get("seq") or 0),
                                "type": str(e.get("type") or "raw"),
                                "payload": e.get("payload") or {},
                            }
                            if ts_dt is not None:
                                kwargs["ts"] = ts_dt
                            s.add(TranscriptEvent(**kwargs))
                        await persist_usage(s, heartbeat_id, hb.model, live_usage)
                        await s.commit()
                    batch.clear()
                except Exception as e:
                    # Don't lose events on a transient DB blip -- keep
                    # them in `batch` and retry next iteration. But DO
                    # warn so a permanent DB outage shows up in logs.
                    _warn("flusher.batch_insert", e)
        finally:
            # Never strand a stopped process if the flusher itself exits during
            # shutdown or another exceptional runner path.
            if steering_paused:
                from zevo.engine.run import process_registry
                process_registry.resume(tk.id)
            # Final drain on shutdown
            if batch:
                try:
                    async with Session() as s:
                        for e in batch:
                            s.add(TranscriptEvent(
                                heartbeat_id=heartbeat_id,
                                seq=int(e.get("seq") or 0),
                                type=str(e.get("type") or "raw"),
                                payload=e.get("payload") or {},
                            ))
                        await persist_usage(s, heartbeat_id, hb.model, live_usage)
                        await s.commit()
                except Exception as e:
                    _warn("flusher.final_drain", e)

    marker_reader = LiveMarkerReader(
        Path(work_dir), tk.id, start_at_end=True,
        log_names=({Path(direct_execution.log_path).name} if direct_execution else
                   set() if tk.agent_id in {"train", "inference"} else None),
    )
    marker_watch_stop = asyncio.Event()

    async def _persist_new_marker_rows() -> None:
        """Commit newly observed marker rows while the activation is running."""
        rows = [
            row for row in pending_phase_inserts
            if not row.get("_live_persisted") and not row.get("_live_inflight")
        ]
        config = dict(config_rows[-1]["extras"]) if config_rows else None
        config_key = json.dumps(config, sort_keys=True, default=str) if config is not None else ""
        last_config_key = getattr(_persist_new_marker_rows, "last_config_key", "")
        if not rows and (not config_key or config_key == last_config_key):
            return

        for row in rows:
            row["_live_inflight"] = True
            row["_live_inflight_revision"] = int(row.get("_live_revision") or 0)
        Session = BackgroundSession
        try:
            async with Session() as live_session:
                for row in rows:
                    values = {k: v for k, v in row.items() if not k.startswith("_")}
                    if values.get("event_type") == "progress":
                        existing = (await live_session.execute(select(ExecutionEvent).where(
                            ExecutionEvent.heartbeat_id == heartbeat_id,
                            ExecutionEvent.attempt_id == str(values.get("attempt_id") or heartbeat_id),
                            ExecutionEvent.event_type == "progress",
                            ExecutionEvent.phase == str(values.get("phase") or ""),
                            ExecutionEvent.current_step == int(values.get("current_step") or 0),
                        ).limit(1))).scalar_one_or_none()
                        if existing is not None:
                            existing.total_steps = max(
                                int(existing.total_steps or 0),
                                int(values.get("total_steps") or 0),
                            )
                            if float(existing.loss or -1.0) < 0:
                                existing.loss = float(values.get("loss", -1.0))
                            existing.extras = {
                                **dict(existing.extras or {}),
                                **dict(values.get("extras") or {}),
                            }
                            existing.ts = (
                                max(existing.ts, values["ts"])
                                if existing.ts else values["ts"]
                            )
                            continue
                    live_session.add(ExecutionEvent(
                        ticket_id=tk.id, heartbeat_id=heartbeat_id, **values,
                    ))
                if config is not None and config_key != last_config_key:
                    live_hb = (await live_session.execute(
                        select(HeartbeatRun).where(HeartbeatRun.id == heartbeat_id)
                    )).scalar_one_or_none()
                    if live_hb is not None:
                        live_hb.resolved_config = {**config, **{key: value for key, value in (live_hb.resolved_config or {}).items()
                            if key in {"mid_training", "execution_phase", "execution_transport", "measurement_revision", "training_finalization", "orchestration_trigger", "repair_target_ticket_ids", "orchestration_child_ticket_ids", "resource_recovery_requested"}}}
                await live_session.commit()
            for row in rows:
                row.pop("_live_inflight", None)
                persisted_revision = int(row.pop("_live_inflight_revision", 0) or 0)
                if int(row.get("_live_revision") or 0) == persisted_revision:
                    row["_live_persisted"] = True
                else:
                    # New metrics arrived while the DB operation was in flight;
                    # leave the row dirty so the next watcher pass writes them.
                    row.pop("_live_persisted", None)
            if config is not None:
                setattr(_persist_new_marker_rows, "last_config_key", config_key)
        except Exception:
            for row in rows:
                row.pop("_live_inflight", None)
                row.pop("_live_inflight_revision", None)
            raise

    async def _watch_local_marker_logs() -> None:
        """Turn markers in a growing local ``*.log`` into live DB rows."""
        try:
            while not marker_watch_stop.is_set():
                for kind, payload in marker_reader.poll():
                    feed_marker_event(kind, payload, direct_execution)
                await _persist_new_marker_rows()
                try:
                    await asyncio.wait_for(marker_watch_stop.wait(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            for kind, payload in marker_reader.poll(finish=True):
                feed_marker_event(kind, payload, direct_execution)
            await _persist_new_marker_rows()
        except Exception as e:
            _warn("live_marker_watch", e)

    flusher_task = asyncio.create_task(_flush_events_periodically())
    marker_watch_task = asyncio.create_task(_watch_local_marker_logs())

    # Emit a synthetic "started" event so subscribers connecting right
    # at boot get a clear first frame.
    event_sink({"type": "heartbeat_started", "payload": {
        "agent_id": tk.agent_id,
        "ticket_id": tk.id,
        "driver": driver.name,
        "model": effective_model,
    }})

    # Load existing conversation messages for this ticket so the agent sees any
    # prior conversation, with protected context and a lossless history snapshot.
    prior_messages = (await session.execute(
        select(TicketMessage).where(TicketMessage.ticket_id == tk.id).order_by(TicketMessage.created_at, TicketMessage.id)
    )).scalars().all()
    from zevo.engine.run.conversation import build_conversation_context
    conversation_for_prompt = build_conversation_context(
        prior_messages, agent_id=tk.agent_id,
        history_path=Path(work_dir) / f"ticket_history_{heartbeat_id}.jsonl",
    )
    conversation_for_prompt.extend(
        await _run_instruction_context(session, run=run, ticket=tk)
    )

    # Export HEARTBEAT_ID so the driver's subprocess env includes it
    # (the cancel endpoint uses it to look up the process in the registry).
    import os as _os
    _os.environ["HEARTBEAT_ID"] = heartbeat_id

    error_message = ""
    failure_origin: FailureOrigin = "agent_execution"
    output: BaseModel | None = None
    exit_code = 0
    typed_activation = not isinstance(inp, FreeformInput)
    try:
        if isinstance(inp, FreeformInput) and tk.agent_id != "orchestrator":
            from zevo.engine.run.freeform_resolution import resolve_work_order
            freeform_request = inp.request
            async def build_resolved(payload, bindings):
                built = await _build_input(agent_id=tk.agent_id, ticket=tk, payload=payload,
                    inputs=bindings, work_dir=work_dir, generation_backend=run.generation_backend,
                    run=run, session=session, specialist_context=specialist_context)
                job = getattr(built, "slurm_job", None)
                resolved_contract = {**contract, "operation": getattr(built, "operation", ""),
                    "phase": getattr(job, "phase", ""),
                    "completion_boundary": "submission" if job and job.enabled else "execution"}
                if isinstance(built, DataTaskInput):
                    resolved_contract["data_plane"] = "remote" if built.device_info_path else "local"
                built = built.model_copy(update={"activation_contract": resolved_contract})
                built = _stage_gpu_runtime_helper(built, work_dir)
                if isinstance(built, InferenceTaskInput):
                    from zevo.engine.run.inference_launch import prepare_launch
                    built = await prepare_launch(session, run, tk, built)
                return built
            inp = await resolve_work_order(driver=driver, blueprint=blueprint, inp=inp,
                ticket=tk, run=run, session=session, bindings=resolved_inputs,
                driver_kwargs={"workspace_dir": work_dir, "stdout_sink": stdout_sink,
                    "event_sink": event_sink, "conversation": conversation_for_prompt,
                    "model_override": effective_model, "sandbox_mode": effective_sandbox},
                build_input=build_resolved)
            resolved_payload = dict(tk.payload)
            resolved_inputs = dict(tk.inputs)
            blueprint = load_agent(tk.agent_id, input_format="typed")
            conversation_for_prompt.append({"author": "user", "body": freeform_request})
        result = await driver.run_agent(
            blueprint=blueprint,
            input_payload=inp,
            workspace_dir=work_dir,
            stdout_sink=stdout_sink,
            event_sink=event_sink,
            conversation=conversation_for_prompt,
            model_override=effective_model,
            sandbox_mode=effective_sandbox,
        )
        output = result.output
        exit_code = result.exit_code
    except asyncio.CancelledError:
        # Daemon/container shutdown used to bypass the entire terminalization
        # tail below because CancelledError is not an Exception. The Claude
        # subprocess disappeared, but its HeartbeatRun remained live until the
        # reconciler's 30-minute stale cutoff. Stop every process owned by this
        # activation and turn the interruption into an ordinary failed attempt
        # so heartbeat/ticket cleanup and bounded retry policy still run.
        from zevo.engine.run import process_registry
        process_registry.cancel(heartbeat_id)
        process_registry.cancel(tk.id)
        exit_code = 1
        error_message = (
            "RuntimeError: activation task was cancelled unexpectedly; "
            "owned process groups were stopped and the attempt was finalized"
        )
    except Exception as e:
        from zevo.engine.agent.drivers.base import SubmissionContractError
        if typed_activation and isinstance(e, SubmissionContractError):
            hb.resolved_config = {**(hb.resolved_config or {}),
                                  "submission_contract_failed_before_dispatch": True}
        exit_code = 1
        error_message = f"{type(e).__name__}: {e}"
    finally:
        log_fh.close()
        _os.environ.pop("HEARTBEAT_ID", None)

    marker_watch_stop.set()
    try:
        await asyncio.wait_for(marker_watch_task, timeout=5.0)
    except asyncio.TimeoutError:
        marker_watch_task.cancel()

    # Emit terminal transcript event so subscribers see a clean close.
    event_sink({"type": "finished", "payload": {
        "exit_code": exit_code,
        "error_message": error_message[:500],
    }})

    # Signal the flusher to drain its tail + exit, and wait for it
    # (bounded) so we don't lose the terminal `finished` event on
    # subscriber reconnects after this function returns.
    try:
        event_queue.put_nowait(None)
    except Exception as e:
        _warn("flusher.stop_signal", e)
    try:
        await asyncio.wait_for(flusher_task, timeout=5.0)
    except asyncio.TimeoutError:
        flusher_task.cancel()

    transcript_bus.cleanup(heartbeat_id)

    runtime_contract_mismatches: dict[str, object] = {}

    # Persist phase markers in one go, each stamped with the activation that
    # emitted it — the orchestrator writes into one ticket across many wakes,
    # and without this the rows are only separable by guessing from `ts`.
    persisted_progress = (await session.execute(select(ExecutionEvent).where(
        ExecutionEvent.heartbeat_id == heartbeat_id,
        ExecutionEvent.event_type == "progress",
    ))).scalars().all()
    persisted_by_step = {
        (str(row.attempt_id or heartbeat_id), str(row.phase or ""), int(row.current_step or 0)): row
        for row in persisted_progress
    }
    for row in pending_phase_inserts:
        values = {k: v for k, v in row.items() if not k.startswith("_")}
        if values.get("event_type") == "progress":
            key = (
                str(values.get("attempt_id") or heartbeat_id),
                str(values.get("phase") or ""),
                int(values.get("current_step") or 0),
            )
            existing = persisted_by_step.get(key)
            if existing is not None:
                existing.total_steps = max(
                    int(existing.total_steps or 0), int(values.get("total_steps") or 0)
                )
                if float(existing.loss or -1.0) < 0:
                    existing.loss = float(values.get("loss", -1.0))
                existing.extras = {
                    **dict(existing.extras or {}), **dict(values.get("extras") or {})
                }
                existing.ts = max(existing.ts, values["ts"]) if existing.ts else values["ts"]
                continue
        elif row.get("_live_persisted"):
            # Phase rows are immutable markers. Progress rows above are always
            # reconciled because a later eval record may have enriched an
            # already-persisted training step.
            continue
        session.add(ExecutionEvent(ticket_id=tk.id, heartbeat_id=heartbeat_id, **values))
    if config_rows:
        await session.refresh(hb, attribute_names=["resolved_config"])
        hb.resolved_config = {**dict(config_rows[-1]["extras"]), **{key: value for key, value in (hb.resolved_config or {}).items()
            if key in {"mid_training", "execution_phase", "execution_transport", "measurement_revision", "training_finalization", "orchestration_trigger", "repair_target_ticket_ids", "orchestration_child_ticket_ids", "resource_recovery_requested"}}}

    # Did the measured stage go looking at its grader?
    #
    # Inference is handed the questions and the output format and nothing else,
    # so that the score it produces is about the model. It cannot be PREVENTED
    # from reading the scorer — the task directory is a shared mount and the
    # stage has a shell — so the next best thing is that doing so cannot pass
    # unnoticed. Agents were reverse-engineering the output columns straight out
    # of the scorer (`grep -nE "response|prediction|read_csv|columns" eval.py`)
    # while `sample_submission.csv`, which exists to answer exactly that, sat
    # beside it unread. A number produced that way measures the stage and its
    # grader together.
    heldout_access_hits: list[str] = []
    validation_selection_hits: list[str] = []

    if tk.lane == "optimization" and tk.agent_id == "data":
        try:
            holdout = dict(run.holdout or {})
            guarded_validation = [
                str(holdout.get(key) or "")
                for key in (
                    "validation_set", "validation_public",
                    "validation_sample_submission",
                    "validation_evaluation_script",
                )
                if str(holdout.get(key) or "")
            ]
            validation_selection_hits = _referenced_paths(
                guarded_validation, pending_events,
            )
            if validation_selection_hits:
                session.add(TicketNotice(
                    ticket_id=tk.id,
                    code="validation.selection_access",
                    severity="error",
                    body=(
                        "**Training-data selection touched hidden Validation "
                        "artifacts.** Referenced: "
                        + ", ".join(f"`{name}`" for name in validation_selection_hits)
                        + ". The Ticket is rejected so Validation content cannot "
                        "shape the training corpus."
                    )[:8000],
                ))
        except Exception as e:
            _warn("validation_selection_check", e)

    if tk.agent_id == "inference":
        try:
            # The eval script of THIS run, whichever ticket carries it — an
            # inference payload does not name it, which is the whole design.
            wanted = []
            sib = (await session.execute(
                select(Ticket.payload).where(
                    Ticket.run_id == tk.run_id, Ticket.agent_id == "evaluation")
            )).scalars().all()
            for pay in sib:
                s = str((pay or {}).get("evaluation_script") or "")
                if s:
                    wanted.append(s)
            hits = _referenced_paths(wanted, pending_events)
            if hits:
                session.add(TicketNotice(
                    ticket_id=tk.id, code="inference.scorer_access", severity="warning",
                    body=(
                        "**This ticket touched files it is not given.** "
                        f"Referenced: {', '.join('`%s`' % h for h in hits)}.\n\n"
                        "Inference is the measured party: it receives the questions "
                        "and `sample_submission.csv`, and the scorer and answers go "
                        "to the evaluation ticket instead, so the score is about the "
                        "model. Output format comes from `sample_submission.csv`. "
                        "Treat this run's number as unattributable until you have "
                        "checked what was read and why."
                    )[:8000],
                ))
        except Exception as e:
            _warn("leak_check", e)

    # Did anything reach for the held-out test set?
    #
    # The run tunes on validation and is judged on test, and the test files are
    # kept off every payload an agent receives so that no stage has a path to
    # them. A shell running on the shared scheduler mount can still go looking;
    # detect that access and reject the result below. Merely recording a warning
    # allowed a contaminated artifact to flow into Train, which made the final
    # score unusable while the pipeline still looked healthy.
    if tk.lane != "held_out_test":
        try:
            holdout = dict(run.holdout or {})
            # BOTH halves of the test lane. The questions-only copy carries no
            # answers, but a loop ticket reading it is still the loop touching
            # the set it is not allowed to see — and it is the half an agent
            # looking for "the test data" is most likely to find.
            guarded = {
                str(holdout.get(k) or "")
                for k in ("test_set", "test_public")
                if str(holdout.get(k) or "")
            }
            for item in holdout.get("test_sets") or []:
                if not isinstance(item, dict):
                    continue
                guarded.update(
                    str(item.get(key) or "")
                    for key in ("test_set", "public")
                    if str(item.get(key) or "")
                )
            heldout_access_hits = _referenced_paths(
                sorted(guarded), pending_events,
            )
            if heldout_access_hits:
                session.add(TicketNotice(
                    ticket_id=tk.id, code="held_out_test.access", severity="error",
                    body=(
                        "**This ticket touched the held-out test set.** "
                        f"Referenced: {', '.join('`%s`' % h for h in heldout_access_hits)}.\n\n"
                        "The test set is the goal this run is measured against, and "
                        "nothing inside the loop is given a path to it — the harness "
                        "scores it separately. This Ticket is failed and none of its "
                        "artifacts may enter the optimization graph. Tune on the "
                        "validation set instead."
                    )[:8000],
                ))
        except Exception as e:
            _warn("holdout_check", e)

    # Keep the activation live until engine validation and artifact publication finish.
    hb.exit_code = exit_code
    hb.error_message = error_message[:2000]
    # Absolute values agree with the live checkpoints (no double charging).
    for field, value in live_usage.values(hb.model).items():
        setattr(hb, field, value)

    from zevo.engine.run.activation_control import finish_superseded_activation
    if await finish_superseded_activation(session, tk, hb):
        hb.finished_at = datetime.now(timezone.utc)
        await session.commit()
        return tk

    # Set before the branch below: only one of the two paths assigns it, and the
    # handoff at the end of this function reads it either way.
    cancelled_by_user = False
    repair_scheduled = False
    training_diagnostics_path = ""
    # Same reason, and it was NOT set: only the success branch binds
    # `artifact_meta`, while the measurements handoff at the end of this
    # function reads it unconditionally. Every FAILED ticket therefore raised
    # `UnboundLocalError` there, and the broad `except` around that call turned
    # it into a WARN line — so the failure was invisible except as log noise,
    # and it fired on exactly the tickets a reader is already looking at.
    #
    # Nothing was lost when it fired (a failed ticket has no score to record
    # and no mirror to raise), but a real error inside `_advance_measurements`
    # was indistinguishable from this one in the log.
    artifact_meta: dict = {}
    deferred_stage_row: InfraInstance | None = None
    prepared_slurm_submission = False
    pending_continuation = None
    await session.refresh(tk)
    cancelled_by_user = tk.status == "cancelled"
    if run.gpu_provider == "cloud" and tk.agent_id in {"data", "train", "inference", "evaluation", "registry"}:
        from zevo.engine.run.cloud_recovery import binding_lost
        if await binding_lost(session, run.id, getattr(inp, "device_info_path", "")):
            # The provider watcher already committed recovery. A late Agent
            # response must not revive this execution or publish stale outputs.
            hb.finished_at = datetime.now(timezone.utc)
            hb.exit_code = 1
            hb.error_message = "Cloud allocation was lost during this activation"
            await session.commit()
            return tk
    if output is None or error_message:
        summary = error_message or "driver produced no output"
        deferred_stage_row = await _latest_slurm_resource_request(session, tk)
        if (
            not cancelled_by_user
            and not heldout_access_hits
            and tk.agent_id in {"data", "train", "inference", "evaluation", "registry"}
            and _slurm_job_was_submitted_by(deferred_stage_row, heartbeat_id)
        ):
            # Submission is already a durable side effect. A malformed
            # non-essential Result (for example an invalid memory update) must
            # not cancel a healthy, registered GPU job and pay to run it again.
            # Keep the exact job, let the watcher observe it, and validate the
            # real artifacts on the normal collect activation.
            status = "deferred"
            tk.status = "waiting_external"
            tk.repair_route = ""
            tk.error_message = ""
            tk.summary = (
                f"Slurm job {deferred_stage_row.instance_id} was registered; "
                "waiting for collect despite an invalid submission Result"
            )[:400]
            session.add(TicketNotice(
                ticket_id=tk.id,
                code="slurm.submission_result_discarded",
                severity="warning",
                body=(
                    "The submission activation registered a finite Slurm "
                    "job, but its typed Result was rejected. Zevo preserved the "
                    "job instead of cancelling/re-submitting it. The later "
                    f"collect activation must report a valid Result. Details: {summary}"
                )[:8000],
            ))
            session.add(HeartbeatResult(
                ticket_id=tk.id,
                heartbeat_id=heartbeat_id,
                agent_id=tk.agent_id,
                status="deferred",
                output={
                    "status": "deferred",
                    "ticket_id": tk.id,
                    "job_id": deferred_stage_row.instance_id,
                    "submission_result_error": summary,
                },
            ))
        else:
            status = "failed"
            tk.error_message = summary[:2000]
            tk.summary = summary[:400]
            repair_scheduled = await _apply_ticket_failure_policy(
                session, tk, error_message=summary, cancelled=cancelled_by_user,
                origin=failure_origin, inp=inp, heartbeat_id=heartbeat_id,
                boundary="held_out_isolation" if heldout_access_hits else None,
                can_diagnose=not is_system_runner,
            )
            session.add(HeartbeatResult(
                ticket_id=tk.id,
                heartbeat_id=heartbeat_id,
                agent_id=tk.agent_id,
                status="failed",
                output={
                    "status": "failed",
                    "ticket_id": tk.id,
                    "error_message": summary,
                    "repair_route": tk.repair_route,
                    "repair_attempts": int(tk.repair_attempts or 0),
                },
            ))
    else:
        # SupervisorAction records a decision, not a specialist Result status.
        # Its action is validated below; even mark_failed is a valid decision.
        failure_origin = (
            "agent_execution"
            if not isinstance(output, SupervisorAction) and getattr(output, "status", None) == "failed"
            else "result_validation"
        )
        if (
            isinstance(output, DataResult)
            and output.status == "succeeded"
            and output.operation == "prepare_run_data"
        ):
            try:
                output = await _bind_system_validation_artifacts(
                    output, run=run, ticket=tk, work_dir=work_dir, inp=inp,
                    session=session,
                )
            # This is an engine-owned post-processing boundary.  A parser,
            # transfer, or validation implementation error must become a normal
            # failed Result so the heartbeat closes and bounded repair can run;
            # allowing it to escape leaves a completed agent displayed as live.
            except DataOutputValidationError as exc:
                failure_origin = "result_validation"
                output = output.model_copy(update={
                    "status": "failed",
                    "error_message": str(exc),
                    "notes": str(exc),
                })
            except Exception as exc:  # noqa: BLE001
                failure_origin = "engine_postprocessing"
                message = f"engine could not prepare frozen Validation artifacts: {exc}"
                output = output.model_copy(update={
                    "status": "failed",
                    "error_message": message,
                    "notes": message,
                })
        status, summary, artifact, artifact_meta = _extract_summary_artifact_meta(
            output, inp=inp, agent_id=tk.agent_id, work_dir=work_dir,
            run_id=tk.run_id, allow_pending_model_save=True,
        )
        if status == "failed":
            error_message = output.error_message or summary
            hb.error_message = error_message[:2000]
        if (
            hb.activation_phase == "collect"
            and tk.agent_id == "train"
            and status == "deferred"
        ):
            # A terminal Train collection may submit a finite continuation from
            # a full trainer checkpoint. Its activation is more accurately
            # described as continuation than as ordinary result collection.
            hb.activation_phase = "continue"
        reported_ticket_id = str(getattr(output, "ticket_id", "") or "")
        if reported_ticket_id != tk.id:
            runtime_contract_mismatches["ticket_id"] = {
                "declared": tk.id,
                "reported": reported_ticket_id or "<missing>",
            }
        if (status in ("succeeded", "degraded") and isinstance(
            output, (InferenceResult, TrainResult),
        )) or (status == "deferred" and isinstance(output, TrainResult)):
            advisory_warnings: list[str] = []
            try:
                realized_configuration = _validate_specialist_yaml(
                    output, inp, advisory_warnings=advisory_warnings,
                )
                artifact_meta["configuration"] = realized_configuration
                if isinstance(output, TrainResult) and isinstance(inp, TrainTaskInput):
                    artifact_meta.update({
                        "base_model": inp.base_model,
                        "training_method": realized_configuration["training_method"],
                    })
                elif isinstance(output, InferenceResult):
                    artifact_meta["base_model"] = realized_configuration["base_model"]
                    diagnostics = load_generation_diagnostics(
                        output.generation_diagnostics_path
                    )
                    artifact_meta["generation_termination"] = (
                        summarize_generation_diagnostics(diagnostics).model_dump(
                            mode="json"
                        )
                    )
            except (OSError, ValueError) as exc:
                runtime_contract_mismatches["configuration_yaml"] = {
                    "declared": "valid, lineage-consistent YAML",
                    "reported": str(exc),
                }
            for warning in advisory_warnings:
                session.add(TicketNotice(
                    ticket_id=tk.id,
                    code="configuration.advisory_drift",
                    severity="warning",
                    body=warning[:8000],
                ))
        if "operation" in resolved_payload and hasattr(output, "operation"):
            expected_operation = str(resolved_payload.get("operation") or "")
            reported_operation = str(getattr(output, "operation", "") or "")
            if reported_operation != expected_operation:
                runtime_contract_mismatches["operation"] = {
                    "declared": expected_operation,
                    "reported": reported_operation or "<missing>",
                }
        if isinstance(inp, InferenceTaskInput) and isinstance(output, InferenceResult):
            from zevo.engine.run.inference_launch import verify_frozen_inputs
            try:
                verify_frozen_inputs(inp.frozen_reuse_artifacts)
            except (OSError, ValueError) as exc:
                runtime_contract_mismatches["frozen_reuse_artifacts"] = {"declared": "unchanged bound files", "reported": str(exc)}
        if status == "deferred":
            if not isinstance(output, (DataResult, TrainResult, InferenceResult, EvaluationResult, RegisterResult)):
                runtime_contract_mismatches["deferred_status"] = {
                    "declared": "engine-owned finite stage resource request",
                    "reported": type(output).__name__,
                }
            elif not isinstance(
                getattr(inp, "slurm_job", None), SlurmStageJobContract
            ) or not inp.slurm_job.enabled:
                runtime_contract_mismatches["deferred_status"] = {
                    "declared": "enabled cluster Slurm contract",
                    "reported": "non-cluster execution",
                }
            else:
                stage_row = await _latest_slurm_resource_request(session, tk)
                deferred_stage_row = stage_row
                if inp.slurm_job.phase == "submit":
                    if isinstance(output, TrainResult) and output.continuation:
                        runtime_contract_mismatches["training_continuation"] = {"declared": "terminal collect only", "reported": "continuation request during submit"}
                    if inp.slurm_job.attempt == 1 and stage_row is None:
                        # The Agent has only prepared/uploaded the first stage.
                        # The engine submits it after every Result/config/script
                        # check below passes.
                        prepared_slurm_submission = True
                    elif (
                        inp.slurm_job.attempt > 1
                        and stage_row is not None
                        and stage_row.id
                        == inp.slurm_job.retry_of_bookkeeping_row_id
                        and stage_row.instance_id == inp.slurm_job.retry_of_job_id
                    ):
                        # A generated implementation failure may be repaired in
                        # the same Ticket. The old terminal row remains immutable;
                        # submission below creates a distinct second attempt.
                        prepared_slurm_submission = True
                    else:
                        runtime_contract_mismatches["deferred_status"] = {
                            "declared": "a new or exact bounded repair submission",
                            "reported": (
                                "the current Slurm bookkeeping rows do not match "
                                "the submit contract"
                            ),
                        }
                elif stage_row is None:
                    runtime_contract_mismatches["deferred_status"] = {
                        "declared": "the exact registered finite Slurm job",
                        "reported": "no cluster InfraInstance row for this Ticket",
                    }
                elif str((stage_row.meta or {}).get("status_path") or "") != (
                    inp.slurm_job.status_path
                ):
                    runtime_contract_mismatches["slurm_status_path"] = {
                        "declared": inp.slurm_job.status_path,
                        "reported": str(
                            (stage_row.meta or {}).get("status_path") or "<missing>"
                        ),
                    }
                elif int(stage_row.gpu_count or 0) != inp.slurm_job.num_gpus:
                    runtime_contract_mismatches["slurm_gpu_count"] = {
                        "declared": inp.slurm_job.num_gpus,
                        "reported": int(stage_row.gpu_count or 0),
                    }
                elif int((stage_row.meta or {}).get("nodes") or 0) != inp.slurm_job.nodes:
                    runtime_contract_mismatches["slurm_nodes"] = {
                        "declared": inp.slurm_job.nodes,
                        "reported": int((stage_row.meta or {}).get("nodes") or 0),
                    }
                elif int((stage_row.meta or {}).get("gpus_per_node") or 0) != (
                    inp.slurm_job.gpus_per_node
                ):
                    runtime_contract_mismatches["slurm_gpus_per_node"] = {
                        "declared": inp.slurm_job.gpus_per_node,
                        "reported": int(
                            (stage_row.meta or {}).get("gpus_per_node") or 0
                        ),
                    }
                elif isinstance(output, TrainResult) and output.continuation:
                    from zevo.engine.run.training_continuation import verify_request
                    try:
                        pending_continuation = await verify_request(session, tk, inp, output, stage_row)
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        runtime_contract_mismatches["training_continuation"] = {"declared": "verified full-state unchanged plan", "reported": str(exc)}
                elif problem := _deferred_collect_problem(inp.slurm_job, stage_row):
                    runtime_contract_mismatches["deferred_status"] = problem
            if isinstance(output, TrainResult) and isinstance(inp, TrainTaskInput):
                try:
                    train_config = load_train_config(output.train_config_path)
                    if train_config.iteration != inp.iteration:
                        raise ValueError("iteration differs from the Train Ticket")
                    if train_config.training.data_selection.source_rows != inp.dataset_rows:
                        raise ValueError(
                            "data_selection.source_rows differs from the bound "
                            "prepared Training row count"
                        )
                except (OSError, ValueError) as exc:
                    runtime_contract_mismatches["train_data_selection"] = {
                        "declared": "valid, bound first-full Training selection",
                        "reported": str(exc),
                    }
        if heldout_access_hits and status in ("succeeded", "degraded"):
            status = "failed"
            summary = (
                "held-out test isolation violated: "
                + ", ".join(heldout_access_hits)
            )
            error_message = summary
            artifact = ""
            artifact_meta = {}
            if hasattr(output, "status"):
                output.status = "failed"
            if hasattr(output, "error_message"):
                output.error_message = summary
        if validation_selection_hits and status in ("succeeded", "degraded"):
            status = "failed"
            summary = (
                "Validation-blind data selection violated: "
                + ", ".join(validation_selection_hits)
            )
            error_message = summary
            artifact = ""
            artifact_meta = {}
            if hasattr(output, "status"):
                output.status = "failed"
            if hasattr(output, "error_message"):
                output.error_message = summary
        if (
            isinstance(output, DataResult)
            and output.status == "succeeded"
            and output.operation == "prepare_run_data"
        ):
            try:
                if not isinstance(inp, DataTaskInput):
                    raise ValueError("DataResult received a non-Data input")
                stored_recipe = load_data_recipe(output.data_recipe_path)
                check_training_row_selection(
                    stored_recipe,
                    iteration=int(tk.iteration or 0),
                    max_training_rows=inp.max_training_rows,
                    n_rows_out=int(output.n_rows_out or 0),
                )
                if stored_recipe.source_identity != inp.expected_source_identity:
                    raise ValueError(
                        "data_recipe.source_identity must exactly copy "
                        "expected_source_identity"
                    )
                if stored_recipe.training_method != inp.training_method:
                    raise ValueError("data_recipe.training_method differs from the Ticket")
                if inp.expected_source_fingerprint:
                    current_source_fingerprint = file_sha256(inp.dataset)
                    if current_source_fingerprint != inp.expected_source_fingerprint:
                        raise ValueError(
                            "source file bytes changed after the Data work order "
                            "was created"
                        )
                    if (
                        stored_recipe.source_fingerprint
                        != inp.expected_source_fingerprint
                    ):
                        raise ValueError(
                            "data_recipe.source_fingerprint must exactly copy "
                            "expected_source_fingerprint (bare 64-character "
                            "lowercase SHA-256 with no prefix)"
                        )
                pinned_methods = inp.configuration_pins.get("method_ids")
                if pinned_methods is not None and list(pinned_methods) != stored_recipe.method_ids:
                    raise ValueError("data_recipe.method_ids violates pinned method_ids")
                from zevo.contracts.data import (
                    validate_recipe_intent, validate_synthesis_authorization,
                    validate_prepared_row_target,
                )
                validate_prepared_row_target(inp.configuration_pins,
                    final_rows=output.n_rows_out,
                    removed_rows=output.system_scoring_duplicates_removed)
                validate_synthesis_authorization(stored_recipe, inp.recipe_intent,
                    generated_rows=output.synthesis_generated_rows,
                    teacher_model=output.synthesis_teacher_model)
                drift = validate_recipe_intent(stored_recipe, inp.recipe_intent)
                if drift:
                    session.add(TicketNotice(
                        ticket_id=tk.id, code="data.recipe_realization", severity="warning",
                        body="Realized recipe differs in descriptive fields: " + ", ".join(drift)
                        + ". Explicit constraints passed; inspect recipe and preparation evidence for semantic compliance.",
                    ))
                if output.remote_dataset_path:
                    package = load_remote_training_package(
                        output.remote_training_package_path
                    )
                    receipt = load_remote_dataset_receipt(
                        output.remote_data_receipt_path
                    )
                    if package.data_signature != receipt.data_signature:
                        raise ValueError(
                            "remote package and receipt data signatures differ"
                        )
                    if receipt.dataset_path != output.remote_dataset_path:
                        raise ValueError(
                            "remote receipt dataset path differs from DataResult"
                        )
                    if receipt.n_rows != output.n_rows_out:
                        raise ValueError(
                            "remote receipt row count differs from DataResult"
                        )
                    realized_signature = package.data_signature
                else:
                    realized_signature = data_recipe_signature(
                        stored_recipe, output.training_dataset_path,
                    )
                artifact_meta.update({
                    "dataset_name": stored_recipe.dataset_name,
                    "dataset_source": stored_recipe.source_identity,
                    "system_scoring_duplicates_removed": int(
                        output.system_scoring_duplicates_removed
                    ),
                    "method_ids": list(stored_recipe.method_ids),
                    "audit_steps": list(stored_recipe.audit_steps),
                    "data_intent_signature": inp.data_intent_signature,
                    "data_signature": realized_signature,
                    "data_recipe": stored_recipe.model_dump(mode="json"),
                    "location": (
                        "remote" if output.remote_dataset_path else "local"
                    ),
                    "remote_data_receipt_path": output.remote_data_receipt_path,
                    "remote_materialization_mode": (
                        output.remote_materialization_mode
                    ),
                    "remote_control_retries": output.remote_control_retries,
                })
                if output.validation_source_path:
                    validation_source = str(
                        (run.holdout or {}).get("validation_set") or ""
                    )
                    if not _same_local_file(
                        output.validation_source_path, validation_source,
                    ):
                        raise ValueError(
                            "engine-bound Validation source differs from Run state"
                        )
                    if output.validation_answer_fields != _answer_fields(
                        dict(run.holdout or {}), "validation",
                    ):
                        raise ValueError(
                            "engine-bound Validation answer fields differ from Run state"
                        )
            except (OSError, ValueError) as exc:
                from zevo.contracts.data import EngineDataCountDeficit
                if isinstance(exc, EngineDataCountDeficit):
                    from zevo.contracts.failure import FailureRecovery
                    failure_origin = "engine_postprocessing"
                    output.failure_recovery = FailureRecovery(
                        scope="fixed_configuration", reason=str(exc),
                        evidence=[f"engine removed {output.system_scoring_duplicates_removed} rows; final count {output.n_rows_out}"],
                        next_action="Review the final row target or authorize an answer-blind replacement preparation; preserve the verified artifacts.",
                    )
                runtime_contract_mismatches["data_recipe"] = {
                    "declared": "exact recipe identity with frozen Validation artifacts",
                    "reported": str(exc),
                }
            if _validation_sets(run) or getattr(run, "mode", "") != "single_stage":
                try:
                    profile = InferenceDataProfile.model_validate_json(
                        Path(output.inference_data_profile_path).read_text(encoding="utf-8")
                    )
                    expected_removed = set(_answer_fields(
                        dict(run.holdout or {}), "validation",
                    ))
                    if set(profile.answer_fields_removed) != expected_removed:
                        raise ValueError(
                            "profile answer_fields_removed differs from Validation contract"
                        )
                    shape = _tabular_shape(output.scoring_public_path)
                    if shape is not None:
                        n_rows, record_fields = shape
                        if profile.n_rows != n_rows:
                            raise ValueError(
                                "profile n_rows differs from questions-only Validation "
                                f"data ({profile.n_rows} != {n_rows})"
                            )
                        if set(profile.record_fields) != record_fields:
                            raise ValueError(
                                "profile record_fields differ from questions-only Validation data"
                            )
                        missing_inputs = sorted(set(profile.input_fields) - record_fields)
                        if missing_inputs:
                            raise ValueError(
                                f"profile input_fields are absent from Validation data: {missing_inputs}"
                            )
                    else:
                        session.add(TicketNotice(
                            ticket_id=tk.id,
                            code="data.profile_shape_unverified",
                            severity="warning",
                            body=(
                                "The inference profile schema is valid, but row/field "
                                "cross-checking is unavailable for this Validation file format."
                            ),
                        ))
                    submission_path = (
                        output.sample_submission_path
                        or str((run.holdout or {}).get("validation_sample_submission") or "")
                    )
                    if not submission_path:
                        raise ValueError(
                            "Data did not preserve or create the required sample submission"
                        )
                    with Path(submission_path).open(
                        "r", encoding="utf-8-sig", newline=""
                    ) as handle:
                        columns = list(next(csv.reader(handle), []))
                    if columns != profile.submission_columns:
                        raise ValueError(
                            "profile submission_columns differ from sample submission"
                        )
                except (OSError, ValueError) as exc:
                    runtime_contract_mismatches["inference_data_profile"] = {
                        "declared": "valid closed answer-free profile",
                        "reported": str(exc),
                    }
        if (
            isinstance(output, DataResult)
            and output.status == "succeeded"
            and output.operation == "scope_problem"
        ):
            # Auto mode: the contract is the artifact. Validate it here, at the
            # runtime-contract boundary, so a malformed ScopingResult fails the
            # Ticket (and enters ordinary repair) before settlement is attempted.
            try:
                from zevo.contracts.scoping import load_scoping_result
                scoping = load_scoping_result(output.scoping_result_path)
                scoped_tests = scoping.effective_test_sets(
                    task_objective=str((tk.payload or {}).get("task_objective") or ""),
                )
                for scoped_test in scoped_tests:
                    for name in ("test_set_path", "test_sample_submission_path"):
                        if not Path(getattr(scoped_test, name)).is_file():
                            raise ValueError(
                                f"{name} does not exist: {getattr(scoped_test, name)}"
                            )
                    if (
                        scoped_test.metric_type == "custom"
                        and not Path(scoped_test.evaluation_script).is_file()
                    ):
                        raise ValueError(
                            "evaluation_script does not exist: "
                            f"{scoped_test.evaluation_script}"
                        )
                artifact_meta.update({
                    "eval_source": scoping.eval_source,
                    "metric": (
                        scoping.metric if len(scoped_tests) == 1 else "suite_average"
                    ),
                    "metric_direction": scoping.metric_direction,
                    "test_rows": sum(item.test_rows for item in scoped_tests),
                    "test_count": len(scoped_tests),
                })
            except (OSError, ValueError) as exc:
                runtime_contract_mismatches["scoping_result"] = {
                    "declared": "valid ScopingResult with existing held-out assets",
                    "reported": str(exc),
                }
        elif isinstance(output, DataResult) and output.status == "succeeded":
            try:
                if not isinstance(inp, DataTaskInput):
                    raise ValueError("DataResult received a non-Data input")
                holdout = dict(run.holdout or {})
                is_private = output.operation == "prepare_holdout_data"
                scoring_source = (
                    inp.scoring_set
                    if is_private
                    else str(holdout.get("validation_set") or "")
                )
                answer_fields = (
                    inp.answer_fields
                    if is_private
                    else _answer_fields(holdout, "validation")
                )
                sample_submission = (
                    output.sample_submission_path
                    or (
                        inp.sample_submission
                        if is_private
                        else str(holdout.get("validation_sample_submission") or "")
                    )
                )
                if getattr(run, "mode", "") == "single_stage" and not _validation_sets(run) and not is_private:
                    if output.remote_dataset_path:
                        from zevo.engine.artifact_validation import DataArtifactReport
                        report = DataArtifactReport(training_rows=output.n_rows_out, validation_rows=0, question_rows=0)
                    else:
                        from zevo.engine.artifact_validation import DataArtifactReport, validate_training_data_artifact
                        report = DataArtifactReport(validate_training_data_artifact(output.training_dataset_path), 0, 0)
                    if report.training_rows != output.n_rows_out:
                        raise ValueError("DataResult row count differs from the prepared dataset")
                else:
                    report = validate_data_artifacts(
                        operation=output.operation,
                        scoring_source=scoring_source,
                        questions=output.scoring_public_path,
                        sample_submission=sample_submission,
                        answer_fields=answer_fields,
                        training_dataset=output.training_dataset_path,
                        remote_training_rows=(
                            output.n_rows_out if output.remote_dataset_path else None
                        ),
                        validation_dataset=output.validation_dataset_path,
                        profile_path=output.inference_data_profile_path,
                    )
                artifact_meta.update({
                    "training_rows": report.training_rows,
                    "validation_rows": report.validation_rows,
                    "question_rows": report.question_rows,
                })
                if is_private:
                    expected_members = {member.name: member for member in inp.suite_members}
                    actual_members = {member.name: member for member in output.suite_members}
                    if set(actual_members) != set(expected_members):
                        raise ValueError(
                            "held-out Data suite results differ from assigned members: "
                            f"expected {sorted(expected_members)}, got {sorted(actual_members)}"
                        )
                    total_rows = report.question_rows
                    for name, member in expected_members.items():
                        produced = actual_members[name]
                        member_report = validate_data_artifacts(
                            operation="prepare_holdout_data",
                            scoring_source=member.scoring_set,
                            questions=produced.scoring_public_path,
                            sample_submission=produced.sample_submission_path,
                            answer_fields=member.answer_fields,
                            profile_path=produced.inference_data_profile_path,
                        )
                        total_rows += member_report.question_rows
                    artifact_meta["suite_member_count"] = 1 + len(expected_members)
                    artifact_meta["suite_question_rows"] = total_rows
            except (OSError, ValueError) as exc:
                runtime_contract_mismatches["data_artifacts"] = {
                    "declared": "valid, source-faithful Data artifacts",
                    "reported": str(exc),
                }
        if isinstance(output, InferenceResult) and output.status == "succeeded":
            try:
                if not isinstance(inp, InferenceTaskInput):
                    raise ValueError("InferenceResult received a non-Inference input")
                report = validate_prediction_artifacts(
                    predictions=output.predictions_path,
                    questions=inp.scoring_set,
                    sample_submission=inp.sample_submission,
                )
                # Measured artifact shape, rather than an Agent-authored echo,
                # owns the persisted row count and columns.
                artifact_meta["n_rows"] = report.rows
                artifact_meta["prediction_columns"] = list(report.columns)
                validation_suite = _validation_sets(run)
                if (
                    tk.lane == "optimization"
                    and not str((tk.payload or {}).get("test_set_name") or "")
                    and validation_suite
                ):
                    primary_name = str(
                        validation_suite[0].get("name") or "Validation"
                    )
                    artifact_meta.update({
                        "suite_member_name": primary_name,
                        "test_set_name": f"{_VALIDATION_MEMBER_PREFIX}{primary_name}",
                        "scoring_set": inp.scoring_set,
                        "suite_primary": True,
                    })
                elif tk.lane == "optimization" and _validation_member_name(tk):
                    artifact_meta.update({
                        "suite_member_name": _validation_member_name(tk),
                        "test_set_name": str(tk.payload["test_set_name"]),
                        "scoring_set": inp.scoring_set, "suite_primary": True,
                    })
                elif tk.lane == "held_out_test":
                    primary_name = str(
                        (tk.payload or {}).get("test_set_name") or "Test"
                    )
                    artifact_meta.update({
                        "suite_member_name": primary_name,
                        "test_set_name": primary_name,
                        "scoring_set": inp.scoring_set,
                        "suite_primary": True,
                    })
                expected_members = {
                    member.name: member for member in inp.suite_members
                }
                for member_result in output.suite_members:
                    member = expected_members.get(member_result.name)
                    if member is None:
                        raise ValueError(
                            f"unassigned inference suite member {member_result.name!r}"
                        )
                    member_report = validate_prediction_artifacts(
                        predictions=member_result.predictions_path,
                        questions=member.scoring_set,
                        sample_submission=member.sample_submission,
                    )
                    if member_report.rows != member_result.n_rows:
                        raise ValueError(
                            f"suite member {member.name!r} row count differs from Result"
                        )
                artifact_meta["suite_member_count"] = 1 + len(
                    output.suite_members
                )
            except (OSError, ValueError) as exc:
                runtime_contract_mismatches["prediction_artifacts"] = {
                    "declared": "valid predictions aligned to assigned inputs",
                    "reported": str(exc),
                }
        if isinstance(output, SupervisorAction) and status in ("succeeded", "degraded"):
            from zevo.engine.run.supervisor_handoff import outcome_error
            handoff_error = await outcome_error(session, tk, output)
            if handoff_error:
                runtime_contract_mismatches["supervisor_handoff"] = {"reported": handoff_error}
        if runtime_contract_mismatches and status in ("succeeded", "degraded", "deferred"):
            status = "failed"
            details = "; ".join(
                f"{key}: {value.get('reported', value) if isinstance(value, dict) else value}"
                for key, value in sorted(runtime_contract_mismatches.items())
            )
            summary = f"runtime experiment contract violated: {details}"[:2000]
            error_message = summary
            artifact = ""
            artifact_meta = {}
            if hasattr(output, "status"):
                output.status = "failed"
            if hasattr(output, "error_message"):
                output.error_message = summary
            if hasattr(output, "summary"):
                output.summary = summary
        if isinstance(output, TrainResult) and status in ("succeeded", "degraded"):
            # Loss evidence is derived from the runner's persisted marker
            # protocol, never copied from Agent prose. Keep it as a small local
            # artifact so the Orchestrator can compare training/Validation loss
            # trends after the Validation metric arrives.
            try:
                # Cluster telemetry normally arrives under the submit
                # heartbeat; Collect may only replay its tail. Summarize the
                # complete Ticket ledger so the history describes the actual
                # Trainer attempt rather than whichever lines Collect printed.
                diagnostic_events = (await session.execute(
                    select(ExecutionEvent).where(
                        ExecutionEvent.ticket_id == tk.id,
                        ExecutionEvent.event_type == "progress",
                    ).order_by(ExecutionEvent.ts, ExecutionEvent.id)
                )).scalars().all()
                registered = (await session.execute(select(WorkloadExecution).where(
                    WorkloadExecution.ticket_id == tk.id,
                ))).scalars().all()
                registrations = {item.id: item for item in registered}
                diagnostic_events = [
                    event for event in diagnostic_events
                    if is_workload_progress(
                        classify_event(event, registrations), agent_id=tk.agent_id,
                    )
                ]
                diagnostics = _training_diagnostics_from_events(diagnostic_events)
                diagnostics_file = Path(work_dir) / "training_diagnostics.json"
                diagnostics_file.write_text(
                    json.dumps(
                        diagnostics.model_dump(mode="json"), indent=2, sort_keys=True,
                    ) + "\n",
                    encoding="utf-8",
                )
                training_diagnostics_path = str(diagnostics_file.resolve())
                artifact_meta["training_diagnostics"] = diagnostics.model_dump(
                    mode="json"
                )
            except (OSError, ValueError) as exc:
                session.add(TicketNotice(
                    ticket_id=tk.id,
                    code="training.diagnostics_unavailable",
                    severity="warning",
                    body=(
                        "The checkpoint remains usable, but the runner could not "
                        f"materialize its loss summary: {exc}"
                    )[:8000],
                ))
        if status in ("succeeded", "degraded"):
            essential_problems: list[str] = []
            for field in _essential_artifact_fields(output, has_scoring_contract=(
                run.mode != "single_stage" or bool(_validation_sets(run)) or tk.lane == "held_out_test"
            )):
                claimed = str(getattr(output, field, "") or "")
                if not claimed:
                    essential_problems.append(f"{field} is empty")
                    continue
                found = _relocate_artifact(claimed, work_dir)
                if found != claimed:
                    setattr(output, field, found)
                problem = _artifact_problem(found)
                if problem:
                    essential_problems.append(f"{field} is {problem}: {found}")
            if essential_problems:
                status = "failed"
                summary = (
                    f"{tk.agent_id} reported usable success without required "
                    "artifacts: " + "; ".join(essential_problems)
                )[:2000]
                error_message = summary
                artifact = ""
                artifact_meta = {}
                if hasattr(output, "status"):
                    output.status = "failed"
                if hasattr(output, "error_message"):
                    output.error_message = summary
        # GenerationBackend-level guard: if the agent claimed success WITH an
        # artifact path, that file/dir MUST really exist and be non-empty.
        # This catches agents that hallucinate success without producing
        # their output (the lazy data agent that never wrote
        # dataset.jsonl). Demote to failure so the run fails here instead
        # of letting a downstream agent crash on a phantom path.
        # A finetuned model left on the REMOTE GPU box is intentionally NOT on
        # this host (inference reads it over ssh; registry pulls only the best one
        # back). Skip the local-existence guard for it — the path is remote.
        if (run.gpu_provider == "cloud" and (getattr(run, "gpu_allocation_mode", None) or "per_stage") == "per_stage"
                and status in ("succeeded", "degraded") and tk.agent_id == "train"
                and bool(getattr(output, "checkpoint_is_remote", False))):
            status = "failed"
            error_message = (
                "Per-stage cloud allocation requires a durable local checkpoint before release. "
                "Download the checkpoint and intermediate checkpoints to work_dir with remote_transfer, "
                "verify the files, and return local checkpoint paths with checkpoint_is_remote=false. "
                "The GPU is retained during this repair."
            )
            summary = error_message
            output.status = "failed"
            output.error_message = error_message
        remote_model = (
            tk.agent_id == "train"
            and bool(getattr(output, "checkpoint_is_remote", False))
        )
        if artifact and status in ("succeeded", "degraded") and not remote_model:
            # A path that is merely mis-written is not a failed ticket: look for
            # the artifact under this ticket's work dir before judging it.
            found = _relocate_artifact(artifact, work_dir)
            if found != artifact:
                print(f"[runner] artifact path corrected: {artifact} -> {found}",
                      file=sys.stderr, flush=True)
                artifact = found
            problem = _artifact_problem(artifact)
            if problem:
                status = "failed"
                summary = (
                    f"agent reported {tk.agent_id} success but its claimed "
                    f"artifact is {problem}: {artifact}"
                )
                error_message = summary
                artifact = ""  # never register a phantom work_product
        if isinstance(output, TrainResult) and status == "succeeded":
            from zevo.engine.run.training_completion import verify_completed_training
            try:
                artifact_meta["training_completion"] = await verify_completed_training(
                    session, tk, output,
                    REPO_ROOT / "playbook" / "runners" / "train_checkpoint.py",
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                status = "failed"
                error_message = summary = f"training completion verification failed: {exc}"
                output.status = "failed"
                output.error_message = error_message
                artifact = ""
                stage_row = await _latest_slurm_resource_request(session, tk)
                if stage_row is not None:
                    stage_row.meta = {**dict(stage_row.meta or {}), "training_completion_repair": True}

        if (isinstance(output, RegisterResult) and isinstance(inp, RegisterTaskInput)
                and inp.model_save_policy and status == "succeeded"):
            # Like other stage finalizers, preservation runs only AFTER the
            # agent has produced validated artifacts. Failures enter the same
            # auto-repair policy below, so the next agent can fix its artifacts.
            from zevo.engine.run.model_save import finalize_registry_model
            try:
                await finalize_registry_model(session, run, tk, inp=inp, output=output, work_dir=work_dir)
                status, summary, artifact, artifact_meta = _extract_summary_artifact_meta(
                    output, inp=inp, agent_id=tk.agent_id, work_dir=work_dir, run_id=tk.run_id,
                )
                if status == "failed":
                    raise ValueError(summary)
            except (OSError, ValueError, RuntimeError) as exc:
                failure_origin = "engine_postprocessing"
                status = "failed"
                error_message = summary = f"model preservation failed: {exc}"[:2000]
                output.status = "failed"
                output.error_message = error_message
                artifact = ""
                artifact_meta = {}

        if (isinstance(output, (DataResult, TrainResult, InferenceResult, EvaluationResult, RegisterResult)) and status == "failed"
            and output.execution_retry_reason.strip()
            and output.execution_retry_action == "resubmit"
            and getattr(getattr(inp, "slurm_job", None), "phase", "") == "collect"):
            stage_row = await _latest_slurm_resource_request(session, tk)
            if stage_row is not None:
                record_execution_repair(stage_row, action=output.execution_retry_action,
                    reason=output.execution_retry_reason, heartbeat_id=heartbeat_id)

        if status == "deferred" and prepared_slurm_submission:
            try:
                deferred_stage_row = await _submit_validated_slurm_stage(
                    session,
                    run=run,
                    ticket=tk,
                    inp=inp,
                    heartbeat_id=heartbeat_id,
                    **({"remote_train_config_path": output.remote_train_config_path}
                       if isinstance(output, TrainResult) else {}),
                    **({"prepared_config_paths": tuple(path for path in (
                        output.inference_config_path, *(member.inference_config_path for member in output.suite_members)
                    ) if path)} if isinstance(output, InferenceResult)
                       and inp.slurm_job.transport == "direct" else {}),
                )
            except Exception as exc:  # submission is part of the stage result
                failure_origin = "engine_postprocessing"
                if not session.is_active:
                    await session.rollback()
                await session.refresh(run)
                await session.refresh(tk)
                await session.refresh(hb)
                status = "failed"
                summary = f"validated Slurm stage could not be submitted: {exc}"[:2000]
                error_message = summary
                artifact = ""
                artifact_meta = {}
                if hasattr(output, "status"):
                    output.status = "failed"
                if hasattr(output, "error_message"):
                    output.error_message = summary
                from zevo.engine.run.repair_progress import TrainingConfigurationReviewRequired
                if isinstance(exc, TrainingConfigurationReviewRequired) and isinstance(output, TrainResult):
                    from zevo.contracts.failure import FailureRecovery
                    output.execution_retry_reason = ""
                    output.failure_recovery = FailureRecovery(
                        scope="fixed_configuration", reason=str(exc), evidence=[summary],
                        next_action="Review the configuration change. If no structured proposal exists, authorize a bounded diagnostic resubmit to prepare one; do not launch altered YAML without reconfigure approval.")
        if run.gpu_provider == "cloud":
            from zevo.engine.run.cloud_recovery import binding_lost
            if await binding_lost(session, run.id, getattr(inp, "device_info_path", "")):
                await session.refresh(tk)
                hb.finished_at = datetime.now(timezone.utc)
                hb.exit_code = 1
                hb.error_message = "Cloud allocation was lost during result validation or publication"
                await session.commit()
                return tk
        # A cancelled ticket stays cancelled. Cancelling SIGTERMs the driver,
        # which surfaces here as a non-zero exit — indistinguishable from a
        # genuine failure unless we look. Overwriting the status lost the fact
        # that a human stopped this, and made the handoff below treat a
        # deliberate stop as a failure worth reacting to.
        await session.refresh(tk)
        if tk.status == "cancelled":
            cancelled_by_user = True
            tk.repair_route = "terminal"
        else:
            cancelled_by_user = False
            if status == "failed":
                repair_scheduled = await _apply_ticket_failure_policy(
                    session,
                    tk,
                    error_message=error_message or summary,
                    cancelled=False,
                    result=output, origin=failure_origin,
                    inp=inp, heartbeat_id=heartbeat_id,
                    boundary="held_out_isolation" if heldout_access_hits else None,
                    can_diagnose=not is_system_runner,
                )
            elif status == "deferred":
                tk.status = "waiting_external"
                tk.repair_route = ""
            else:
                tk.status = (
                    "succeeded"
                    if status == "succeeded"
                    else "degraded"
                    if status == "degraded"
                    else "skipped"
                )
                tk.repair_route = ""
        if status == "failed" and (tk.error_message or "").startswith(f"Repair stopped after {MAX_UNCHANGED_FAILURES} unchanged failures:"):
            summary = tk.error_message
        _set_current_ticket_outcome_text(tk, status=status, summary=summary)
        if status in ("succeeded", "degraded"):
            _apply_run_score_monitor(run, tk, output, artifact_meta)
        if (not cancelled_by_user and status == "succeeded"
                and isinstance(output, InferenceResult) and isinstance(inp, InferenceTaskInput)):
            from zevo.engine.run.inference_completion import record_completion
            await record_completion(session, ticket=tk, heartbeat=hb, inp=inp, result=output,
                primary_name=str(artifact_meta.get("suite_member_name") or inp.test_set_name or "Validation"))
        session.add(HeartbeatResult(
            ticket_id=tk.id, heartbeat_id=heartbeat_id, agent_id=tk.agent_id,
            status=status, output=output.model_dump(),
        ))
        # Work products — register EVERY local artifact this agent produced
        # (script + output), so a ticket's artifact list is complete + uniform
        # across agents, not just one file. The rich meta rides on the primary
        # OUTPUT; scripts get bare meta.
        if artifact and status in ("succeeded", "degraded"):
            if isinstance(output, EvaluationResult):
                # Evaluation's metrics are materialized to `artifact` already.
                # A custom Task scorer also leaves the exact Bash wrapper and
                # captured diagnostics that ran it, so the deterministic call
                # is inspectable without an LLM transcript.
                items = [(artifact, "metrics", dict(artifact_meta or {}))]
                for name, role in (
                    ("evaluate.sh", "evaluation_command"),
                    ("evaluate.log", "evaluation_log"),
                    ("phase-report.json", "phase_report"),
                ):
                    candidate = str(Path(output.metrics_path).parent / name)
                    if not _artifact_problem(candidate):
                        items.append((candidate, role, {}))
                if output.suite_members:
                    for member in output.suite_members:
                        items.append((
                            member.metrics_path,
                            "metrics",
                            {
                                "suite_member_name": member.name,
                                "score": member.score,
                                "suite_primary": False,
                            },
                        ))
            elif isinstance(output, RegisterResult):
                # The manifest owns the selected version, score, retention
                # decision, and model path. RegisterResult deliberately reports
                # only paths, so derive the retained-model WorkProduct from the
                # validated manifest metadata instead of a second agent echo.
                items = [
                    (output.registry_path, "registry_entry", dict(artifact_meta or {})),
                ]
                retained_model = str(artifact_meta.get("model_path") or "")
                if artifact_meta.get("retained") and retained_model:
                    items.append(
                        (retained_model, "retained_model", dict(artifact_meta or {}))
                    )
                if output.register_script_path:
                    items.append((output.register_script_path, "script", {}))
            else:
                items = []
                for field, role in _TICKET_ARTIFACTS.get(tk.agent_id, []):
                    v = getattr(output, field, "")
                    if isinstance(v, str) and v:
                        # The first artifact ACTUALLY PRESENT is the primary
                        # output and carries measured metadata. Held-out Data
                        # has no training_dataset_path, so using the manifest
                        # index here used to leave its scoring_questions row
                        # without the measured Test row count.
                        items.append((
                            v, role,
                            dict(artifact_meta or {}) if not items else {},
                        ))
                if isinstance(output, InferenceResult) and isinstance(
                    inp, InferenceTaskInput
                ):
                    # A role-only downstream binding means the suite primary.
                    # Stamp every primary Inference artifact, not just the
                    # first/output item, so config/script reuse cannot resolve
                    # to whichever member happened to be inserted last.
                    for item_index, (item_path, item_role, item_meta) in enumerate(items):
                        items[item_index] = (
                            item_path,
                            item_role,
                            {**item_meta, "suite_primary": True,
                             **{key: artifact_meta[key] for key in ("suite_member_name", "test_set_name")
                                if key in artifact_meta}},
                        )
                    assigned_members = {
                        member.name: member for member in inp.suite_members
                    }
                    for member_result in output.suite_members:
                        member_input = assigned_members[member_result.name]
                        member_config = load_inference_config(
                            member_result.inference_config_path
                        )
                        member_diagnostics = load_generation_diagnostics(
                            member_result.generation_diagnostics_path
                        )
                        member_report = validate_prediction_artifacts(
                            predictions=member_result.predictions_path,
                            questions=member_input.scoring_set,
                            sample_submission=member_input.sample_submission,
                        )
                        member_meta = {
                            "suite_member_name": member_result.name,
                            "test_set_name": member_result.test_set_name,
                            "scoring_set": member_input.scoring_set,
                            "n_rows": member_report.rows,
                            "n_requests": member_result.n_requests,
                            "n_unparseable": member_result.n_unparseable,
                            "prediction_columns": list(member_report.columns),
                            "base_model": member_config.base_model,
                            "configuration": member_config.model_dump(mode="json"),
                            "generation_termination": (
                                summarize_generation_diagnostics(
                                    member_diagnostics
                                ).model_dump(mode="json")
                            ),
                            "suite_primary": False,
                        }
                        items.extend([
                            (
                                member_result.predictions_path,
                                "predictions",
                                member_meta,
                            ),
                            (
                                member_result.generation_diagnostics_path,
                                "generation_diagnostics",
                                {
                                    "suite_member_name": member_result.name,
                                    "test_set_name": member_result.test_set_name,
                                    "suite_primary": False,
                                },
                            ),
                            (
                                member_result.inference_config_path,
                                "inference_config",
                                {
                                    "suite_member_name": member_result.name,
                                    "test_set_name": member_result.test_set_name,
                                    "suite_primary": False,
                                },
                            ),
                        ])
                if (
                    isinstance(output, DataResult)
                    and output.operation == "prepare_holdout_data"
                    and isinstance(inp, DataTaskInput)
                ):
                    primary_name = str(inp.test_set_name or "Test")
                    for item_index, (item_path, item_role, item_meta) in enumerate(items):
                        items[item_index] = (
                            item_path, item_role,
                            {**item_meta, "suite_member_name": primary_name, "suite_primary": True},
                        )
                    for member in output.suite_members:
                        member_input = next(
                            assigned for assigned in inp.suite_members
                            if assigned.name == member.name
                        )
                        member_report = validate_data_artifacts(
                            operation="prepare_holdout_data",
                            scoring_source=member_input.scoring_set,
                            questions=member.scoring_public_path,
                            sample_submission=member.sample_submission_path,
                            answer_fields=member_input.answer_fields,
                            profile_path=member.inference_data_profile_path,
                        )
                        member_meta = {
                            "suite_member_name": member.name,
                            "suite_primary": False,
                            "question_rows": member_report.question_rows,
                        }
                        items.extend([
                            (member.scoring_public_path, "scoring_questions", member_meta),
                            (member.inference_data_profile_path, "inference_data_profile", member_meta),
                            (member.sample_submission_path, "sample_submission", member_meta),
                        ])
                if isinstance(output, TrainResult):
                    # The primary final model is the default checkpoint for
                    # downstream bindings. Intermediate models share the role
                    # so an Orchestrator may select one by exact WorkProduct id.
                    if items and items[0][1] == "checkpoint":
                        items[0][2]["checkpoint_kind"] = "final"
                    for checkpoint in output.intermediate_checkpoints:
                        items.append((
                            checkpoint.path,
                            "checkpoint",
                            {
                                "checkpoint_kind": "intermediate",
                                "step": checkpoint.step,
                                "epoch": checkpoint.epoch,
                                "retention_reason": checkpoint.retention_reason,
                                "save_only_model": True,
                                "base_model": artifact_meta.get("base_model", ""),
                                "training_method": artifact_meta.get("training_method", ""),
                            },
                        ))
                    if training_diagnostics_path:
                        items.append((
                            training_diagnostics_path,
                            "training_diagnostics",
                            {"source": "engine_execution_events"},
                        ))
                if not items:  # fallback: at least the primary artifact
                    items = [(artifact, _role_for(tk.agent_id), dict(artifact_meta or {}))]
            for path, role, wp_meta in _unique_work_products(items):
                is_remote = (
                    tk.agent_id == "train" and role == "checkpoint" and remote_model
                ) or (
                    tk.agent_id == "data"
                    and role in {"training_dataset", "remote_data_profile"}
                    and bool(getattr(output, "remote_dataset_path", ""))
                    and path in {
                        output.remote_dataset_path, output.remote_data_profile_path,
                    }
                )
                if is_remote:
                    # UI shows "on remote (transient)" instead of a scary "missing".
                    wp_meta = {**wp_meta, "location": "remote"}
                elif path != artifact:
                    # The PRIMARY artifact is existence-checked above, and a
                    # miss there fails the ticket. The secondary ones were not
                    # checked at all, so a mistyped `log_path` or an eval file
                    # the agent claimed but never wrote became a row in the
                    # Artifacts panel that opens onto nothing. Correct the path
                    # the same way, and skip the row if there is really no file
                    # — a missing script is not worth failing a good ticket for,
                    # but it is not worth listing either.
                    found = _relocate_artifact(path, work_dir)
                    if _artifact_problem(found):
                        print(f"[runner] skipping unregistered artifact {path!r} "
                              f"({_artifact_problem(found)})", file=sys.stderr, flush=True)
                        continue
                    path = found
                session.add(WorkProduct(
                    ticket_id=tk.id, role=role, path=path, meta=wp_meta,
                ))

        # Workers may report small durable lessons for their own
        # later Tickets in this Run.  The savepoint keeps a memory persistence
        # bug from rolling back an otherwise valid Ticket and its artifacts.
        # Failed work may contribute verified, scoped facts; cancelled work cannot.
        if status in ("succeeded", "degraded", "failed") and not cancelled_by_user:
            memory_updates = list(getattr(output, "memory_updates", []) or [])
            if memory_updates:
                try:
                    async with session.begin_nested():
                        await persist_memory_updates(
                            session,
                            run=run,
                            ticket=tk,
                            updates=memory_updates,
                            source_status=status,
                            current_applicability=applicability_for(run, tk),
                            current_environment=memory_environment(run, tk, inp),
                        )
                except Exception as exc:  # noqa: BLE001
                    _warn("memory_persist", exc)
                    session.add(TicketNotice(
                        ticket_id=tk.id,
                        code="memory.persistence_failed",
                        severity="warning",
                        body=(
                            "**Agent memory could not be persisted.** The Ticket "
                            "result and artifacts remain valid, but later Tickets "
                            "will not receive these reported lessons."
                        ),
                    ))

    if not cancelled_by_user and status == "deferred" and pending_continuation is not None:
        deferred_stage_row.meta = {**dict(deferred_stage_row.meta or {}), "training_continuation": pending_continuation}
        tk.status = "queued"
        hb.activation_phase = "continue"
    elif not cancelled_by_user and status == "deferred" and deferred_stage_row is not None:
        # This is the ownership boundary: all local configuration/script
        # checks and the durable JOBID/status-path registration have passed.
        # Only now may the deterministic watcher stream or poll this job.
        await session.refresh(deferred_stage_row)
        if (inp.slurm_job.phase == "collect"
                and deferred_stage_row.id == inp.slurm_job.bookkeeping_row_id):
            state = _return_slurm_collect_to_watcher(deferred_stage_row, heartbeat_id=heartbeat_id)
        else:
            state = _commit_slurm_submission(
                deferred_stage_row,
                heartbeat_id=heartbeat_id,
                stdout_path=inp.slurm_job.stdout_path,
                stderr_path=inp.slurm_job.stderr_path,
            )
        prefix = "Running" if state == "RUNNING" else "Waiting"
        if (deferred_stage_row.meta or {}).get("stage_queue"):
            body = "Waiting: stage preparation is complete; waiting for the shared run allocation."
        elif prefix == "Running":
            tk.status = "running"
            body = (
                f"Running: workload {deferred_stage_row.instance_id} is running; "
                "Zevo will collect and validate its outputs after it finishes."
            )
        elif state in _SLURM_TERMINAL_STATES:
            body = f"Waiting: workload {deferred_stage_row.instance_id} finished; output collection is pending."
        else:
            body = (
                f"Waiting: workload {deferred_stage_row.instance_id} was submitted "
                "and registered; Zevo is waiting for execution to start."
            )
        await _add_slurm_stage_message_once(
            session,
            ticket=tk,
            job=deferred_stage_row,
            prefix=prefix,
            body=body,
        )
    elif (
        not cancelled_by_user
        and status == "succeeded"
        and isinstance(getattr(inp, "slurm_job", None), SlurmStageJobContract)
        and inp.slurm_job.enabled
    ):
        completed_stage_row = await _latest_slurm_resource_request(session, tk)
        if completed_stage_row is not None:
            await _add_slurm_stage_message_once(
                session,
                ticket=tk,
                job=completed_stage_row,
                prefix="Done",
                body=(
                    f"Done: workload {completed_stage_row.instance_id} completed; "
                    f"the {tk.agent_id} Result and all required artifacts passed "
                    "Zevo validation."
                ),
            )

    instruction_id = str(activation_payload.get("run_instruction_id") or "")
    if (
        instruction_id
        and not cancelled_by_user
        and status in {"succeeded", "degraded", "deferred"}
    ):
        instruction = await session.get(RunInstruction, instruction_id)
        if (
            instruction is not None
            and instruction.run_id == tk.run_id
            and instruction.status in {"queued", "delivered", "scheduled"}
        ):
            instruction.status = "applied"
            instruction.updated_at = datetime.now(timezone.utc)
            if not (instruction.agent_response or "").strip():
                instruction.agent_response = (
                    f"{tk.agent_id.title()} applied this instruction."
                )

    hb.finished_at = datetime.now(timezone.utc)
    if status == "deferred" and pending_continuation is not None and not cancelled_by_user:
        from zevo.engine.run.training_continuation import queue_continuation
        await queue_continuation(session, tk, hb, deferred_stage_row, pending_continuation)
    await session.commit()

    if status == "deferred" and not cancelled_by_user:
        # The LLM activation ends here. A deterministic backend watcher owns
        # Slurm polling and will re-queue this same Ticket after the exact job
        # reaches a terminal state. Do not wake the Orchestrator in between.
        return tk

    if repair_scheduled:
        await _queue_ticket_repair(session, tk)
        return tk

    from zevo.engine.run.gpu_lifecycle import finish_stage
    try:
        await finish_stage(session, run, tk)
    except Exception as exc:
        _warn("stage_resource_cleanup", exc)

    # Mirror only this Run's committed Registry entry. Keep the DB bridge in a
    # separate transaction: a malformed Registry document is reported without
    # poisoning the Ticket session needed for the supervisor handoff.
    if isinstance(output, RegisterResult) and output.status == "succeeded" and output.registry_path:
        try:
            from zevo.engine.persistence import upsert_registry_from_manifest
            from zevo.db import get_session_factory
            MirrorSession = get_session_factory()
            async with MirrorSession() as mirror_session:
                await upsert_registry_from_manifest(
                    mirror_session,
                    registry_manifest_path=output.registry_path,
                    run_id=tk.run_id or "",
                )
        except Exception as e:
            _warn("registry_manifest_mirror", e)
            # Mirroring uses its own session, so a malformed Registry row can
            # never expire the Ticket objects needed for the supervisor handoff.

    # The child POST made during an Orchestrator activation only persists the
    # Ticket.  Release its execution signal now, after this heartbeat's result,
    # final status, and finished_at have all been validated and committed.
    # Consequently an in-progress "starting …" message cannot run the next
    # stage beside the Orchestrator that authored it.
    if tk.agent_id == "orchestrator" and not cancelled_by_user:
        from zevo.engine.run.execution_repair import release_reviewed_repairs
        if tk.status in ("succeeded", "degraded") and isinstance(output, SupervisorAction):
            await release_reviewed_repairs(session, tk, heartbeat_id)
        await _release_emitted_child(
            session,
            supervisor=tk,
            output=output,
            heartbeat_id=heartbeat_id,
        )

    # Reactive supervisor: after any non-orchestrator ticket
    # completes, refresh and wake the run's one supervisor ticket. This is the
    # "reactive loop" that
    # turns the orchestrator from a one-shot planner into a supervisor.
    # A ticket that was ALREADY finished before this wake does not announce
    # itself again. Re-opening a completed ticket is a normal thing to do — to
    # inspect a checkpoint, to answer a question about it — and the agent knows
    # it: told to re-run one with no new instruction, it verified the artifact
    # and reported success, which is the correct outcome for what it was asked.
    # But the supervisor reads "child finished" as "advance the pipeline", so
    # that success re-fired a step the run had already taken.
    if (
        tk.agent_id != "orchestrator"
        and not cancelled_by_user
        and status_at_pickup not in TERMINAL_TICKET_STATUSES
    ):
        # Auto mode: the scoping Ticket is Run Setup, not a pipeline stage. Its
        # completion settles the scoring contract onto the Run and creates the
        # supervisor; a terminal failure fails the Run. There is no
        # Orchestrator to wake before that, and no measurement to record.
        from zevo.engine.run.scoping import complete_scoping, is_scoping_ticket
        if is_scoping_ticket(tk):
            try:
                await complete_scoping(session, tk, output)
            except Exception as e:  # noqa: BLE001
                _warn("scoping_settlement", e)
            return tk
        from zevo.engine.run.adaptive_training import is_checkpoint_stage
        if is_checkpoint_stage(tk):
            return tk
        from zevo.engine.run.remeasurement import intercept_completion
        if await intercept_completion(session, tk):
            return tk
        # Both score series are written here. The held-out mirror is deliberately
        # not raised from ordinary Inference completion: Orchestrator first
        # creates Validation Evaluation, and only its completion starts the
        # private Test chain. Validation therefore always precedes Test.
        try:
            await _advance_measurements(
                session, tk, extract_score(artifact_meta or {}), output,
            )
        except Exception as e:
            _warn("measurements", e)
        await _wake_after_measurement(session, tk)

    return tk


# ─────────────────────────── the held-out lane ───────────────────────────────
#
# The orchestrator optimizes the validation set; nobody optimizes the test set.
# Every time the loop measures a model on validation, the harness quietly
# measures the SAME model on the test set and files the result where no agent
# reads. That is what makes the run's headline number worth anything: it was
# never available to the process that chose the model, so it could not have
# been chosen for.
#
# The lane is three hops, each triggered by the completion of the last:
#   1. validation Evaluation is created   -> mirror its inference on test
#   2. the mirror succeeds                 -> score it with the user's eval.py
#   3. that eval succeeds                  -> record the number, tell no one
#
# Held-out tickets never wake the supervisor, so the loop does not even see
# them finish.


def _current_iteration(run: Run) -> int:
    """Which iteration the run is in: 0 until the baseline is on the board.

    The baseline probe IS iteration 0, so the phase that produces it cannot
    also be iteration 1. `iterations_completed` counts Validation-measured
    trained candidates; the baseline's own entry in `history` tells setup from
    the first training loop.
    """
    has_baseline = any(
        isinstance(h, dict) and h.get("source") == "baseline"
        for h in (run.history or [])
    )
    return int(run.iterations_completed or 0) + 1 if has_baseline else 0


async def _record_prepared_scoring_data(
    session: AsyncSession, run: Run, ticket: Ticket, result: BaseModel,
) -> None:
    """Record the engine-bound scoring package once and for good.

    Optimization Data returns before the engine creates these artifacts and
    never receives their paths. Private held-out Data still owns only exact
    answer removal for Test. Freezing the resulting paths here keeps every
    iteration on one population and one output schema.
    """
    path = str(getattr(result, "scoring_public_path", "") or "")
    is_held_out_test = ticket.lane == "held_out_test"
    holdout = dict(run.holdout or {})
    changed = False

    if is_held_out_test:
        test_set_name = str((ticket.payload or {}).get("test_set_name") or "test")
        suite = _heldout_test_sets(run)
        prepared_members = {
            test_set_name: (
                path,
                str(getattr(result, "inference_data_profile_path", "") or ""),
            ),
            **{
                member.name: (
                    member.scoring_public_path,
                    member.inference_data_profile_path,
                )
                for member in getattr(result, "suite_members", [])
            },
        }
        for item in suite:
            prepared = prepared_members.get(item["name"])
            if prepared is None:
                continue
            public_path, profile_path = prepared
            if public_path and not item.get("public"):
                item["public"] = public_path
                changed = True
            if profile_path and not item.get("inference_data_profile"):
                item["inference_data_profile"] = profile_path
                changed = True
        if changed:
            holdout["test_sets"] = suite
            # The scalar projection keeps old dashboard/run readers useful.
            if suite:
                holdout["test_public"] = suite[0].get("public", "")
    else:
        if path and not holdout.get("validation_public"):
            # The first prepared copy is the one the run is scored on.
            holdout["validation_public"] = path
            changed = True

    # The engine supplies the Validation binding after optimization Data has
    # finished. The Setting-owned evaluator remains fixed independently from
    # Test, and the binding remains fixed across iterations.
    if not is_held_out_test:
        profile_path = str(
            getattr(result, "inference_data_profile_path", "") or ""
        )
        if profile_path and not holdout.get("inference_data_profile"):
            try:
                profile = InferenceDataProfile.model_validate_json(
                    Path(profile_path).read_text(encoding="utf-8")
                )
            except (OSError, ValueError) as exc:
                raise ValueError(
                    "The engine produced an invalid inference_data_profile: "
                    f"{exc}"
                ) from exc
            expected_removed = set(_answer_fields(holdout, "validation"))
            if set(profile.answer_fields_removed) != expected_removed:
                raise ValueError(
                    "inference_data_profile.answer_fields_removed must exactly "
                    "match the recorded Validation answer fields"
                )
            holdout["inference_data_profile"] = profile_path
            changed = True

        for field, attr in (
            # The frozen raw Validation population. Train may render a
            # temporary method-specific eval view, but Data never receives or
            # authors this artifact.
            ("validation_dataset", "validation_dataset_path"),
            ("validation_sample_submission", "sample_submission_path"),
        ):
            written = str(getattr(result, attr, "") or "")
            if written and not holdout.get(field):
                holdout[field] = written
                changed = True

    if not changed:
        return
    run.holdout = holdout
    await session.commit()


def _heldout_test_sets(run: Run) -> list[dict[str, Any]]:
    """Return mutable copies of this Run's named held-out Test contracts."""
    holdout = dict(run.holdout or {})
    raw = list(holdout.get("test_sets") or [])
    if raw:
        return [dict(item) for item in raw]
    test_set = str(holdout.get("test_set") or "")
    if not test_set:
        return []
    return [{
        "name": "test",
        "test_set": test_set,
        "inference_query": str(
            holdout.get("validation_inference_query")
            or run.task_objective
            or "Produce the requested prediction for this input."
        ),
        "sample_submission": str(holdout.get("test_sample_submission") or ""),
        "metric": run.metric,
        "metric_direction": run.metric_direction,
        "answer_fields": list(_answer_fields(holdout, "test")),
        "metric_type": str(holdout.get("test_metric_type") or "builtin"),
        "evaluation_script": str(holdout.get("test_evaluation_script") or ""),
        "evaluator_sha256": str(holdout.get("test_evaluator_sha256") or ""),
        "public": str(holdout.get("test_public") or ""),
        "inference_data_profile": "",
    }]


def _heldout_test_set(run: Run, name: str) -> dict[str, Any] | None:
    return next(
        (item for item in _heldout_test_sets(run) if item["name"] == name),
        None,
    )


_VALIDATION_MEMBER_PREFIX = "validation:"


def _validation_member_name(ticket: Ticket) -> str:
    raw = str((ticket.payload or {}).get("test_set_name") or "")
    return raw[len(_VALIDATION_MEMBER_PREFIX):] if raw.startswith(
        _VALIDATION_MEMBER_PREFIX
    ) else ""


def _is_validation_suite_mirror(ticket: Ticket) -> bool:
    return ticket.lane == "optimization" and bool(_validation_member_name(ticket))


def _validation_set(run: Run, name: str) -> dict[str, Any] | None:
    return next(
        (item for item in _validation_sets(run) if str(item.get("name")) == name),
        None,
    )


async def _spawn_validation_suite_evals(
    session: AsyncSession, run: Run, source: Ticket, *, enqueue: bool = True,
) -> list[Ticket]:
    """Score suite outputs produced by one model-scoped Inference job.

    This creates no GPU Inference tickets. Every non-primary prediction was
    produced inside ``source``'s one allocation and is handed to its own
    deterministic Evaluation ticket.
    """
    suite = _validation_sets(run)
    if len(suite) <= 1:
        return []
    products = (await session.execute(
        select(WorkProduct).where(
            WorkProduct.ticket_id == source.id,
            WorkProduct.role == "predictions",
        ).order_by(WorkProduct.created_at.asc())
    )).scalars().all()
    created: list[Ticket] = []
    for item in suite[1:]:
        name = str(item.get("name") or "")
        product = next((
            candidate for candidate in products
            if str((candidate.meta or {}).get("suite_member_name") or "") == name
        ), None)
        if product is None:
            raise ValueError(
                f"Inference suite did not register predictions for {name!r}"
            )
        evaluation = await _spawn_validation_eval(
            session, run, source, member_name=name,
            predictions_product=product, enqueue=enqueue,
        )
        if evaluation is not None:
            created.append(evaluation)
    return created


async def _next_evaluation_ticket_id(session: AsyncSession, prefix: str) -> str:
    """Allocate past existing numeric IDs, including gaps left by consolidation."""
    ids = (await session.scalars(
        select(Ticket.id).where(Ticket.id.startswith(prefix))
    )).all()
    numbers = [int(value[len(prefix):]) for value in ids
               if value[len(prefix):].isdigit()]
    return f"{prefix}{max(numbers, default=0) + 1:03d}"


async def _spawn_validation_eval(
    session: AsyncSession, run: Run, source: Ticket, *,
    member_name: str = "",
    predictions_product: WorkProduct | None = None,
    enqueue: bool = True,
    ticket_id: str = "",
    reuse_source_ticket: bool = False,
) -> Ticket | None:
    """Score one engine-created Validation-suite inference."""
    from zevo.contracts.tickets import validate_stored_payload
    from zevo.engine.run.wakeup import queue_wakeup

    name = member_name or _validation_member_name(source)
    item = _validation_set(run, name)
    if item is None:
        return None
    marker = f"{_VALIDATION_MEMBER_PREFIX}{name}"
    duplicate = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run.id,
            Ticket.lane == "optimization",
            Ticket.agent_id == "evaluation",
            ~Ticket.id.startswith("mid-eval-"), ~Ticket.id.startswith("mid-infer-"),
            Ticket.iteration == int(source.iteration or 0),
        )
    )).scalars().all()
    existing = next((
        candidate for candidate in sorted(duplicate, key=lambda row: (row.created_at, row.id))
        if (reuse_source_ticket or (candidate.payload or {}).get("test_set_name") == marker)
        and str(((candidate.inputs or {}).get("predictions") or {}).get(
            "source_ticket_id"
        ) or "") == source.id
    ), None)
    if existing is not None:
        return existing

    payload = validate_stored_payload(
        agent_id="evaluation",
        input_format="typed",
        payload={
            "test_set_name": marker,
            "metric": str(item.get("metric") or ""),
            "evaluation_config": ({"prediction_column": item["prediction_column"]}
                                  if item.get("prediction_column") else {}),
            "scoring_set": str(item.get("validation_set") or ""),
            "evaluation_script": str(item.get("evaluation_script") or ""),
            "evaluator_sha256": str(item.get("evaluator_sha256") or ""),
            "answer_fields": list(item.get("answer_fields") or []),
            "sample_submission": str(item.get("sample_submission") or ""),
            "code_execution_adapter": str(
                item.get("code_execution_adapter") or ""
            ),
        },
    )
    prediction_binding = (
        {
            "source_ticket_id": source.id,
            "artifact_role": "predictions",
            "work_product_id": predictions_product.id,
            "path": predictions_product.path,
        }
        if predictions_product is not None else
        {
            "source_ticket_id": source.id,
            "artifact_role": "predictions",
            "work_product_id": "",
            "path": "",
        }
    )
    ticket = Ticket(
        id=ticket_id or await _next_evaluation_ticket_id(
            session, f"validation-eval-{run.id[:8]}-"),
        run_id=run.id,
        agent_id="evaluation",
        status="queued",
        input_format="typed",
        lane="optimization",
        iteration=int(source.iteration or 0),
        payload=payload,
        customization={},
        inputs={"predictions": prediction_binding},
        summary=f"validation suite · {name}",
    )
    session.add(ticket)
    await session.commit()
    if enqueue:
        await queue_wakeup(
            session,
            agent_id="evaluation",
            ticket_id=ticket.id,
            source="handoff",
            reason=f"scoring Validation suite member {name}",
        )
    return ticket


async def _spawn_holdout_data(
    session: AsyncSession, run: Run, source: Ticket, *, test_set_name: str = "",
    enqueue: bool = True,
) -> Ticket | None:
    """Prepare every missing Test member in one private Data ticket."""
    from zevo.engine.run.wakeup import queue_wakeup

    suite = _heldout_test_sets(run)
    missing = [item for item in suite if not item.get("public")]
    if not missing:
        return None
    primary = next(
        (item for item in missing if item["name"] == test_set_name),
        missing[0],
    )
    existing = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run.id,
            Ticket.lane == "held_out_test",
            Ticket.agent_id == "data",
        )
    )).scalars().all()
    active = next((
        ticket for ticket in existing
        if ticket.status in ("queued", "running", "repairing", "awaiting_input", "waiting_external")
    ), None)
    if active is not None:
        return active
    tid = f"holdout-data-{run.id[:8]}-{len(existing) + 1:03d}"
    payload = validate_stored_payload(
        agent_id="data", input_format="typed", payload={
            "operation": "prepare_holdout_data",
            "test_set_name": primary["name"],
            "dataset_source": "", "dataset": "",
            "dataset_split": "", "dataset_config": "",
            "data_query": "", "training_method": "",
            "scoring_set": primary["test_set"],
            "answer_fields": list(primary["answer_fields"]),
            "metric_type": str(primary.get("metric_type") or "builtin"),
            "metric": primary["metric"],
            "evaluation_script": str(primary.get("evaluation_script") or ""),
            "evaluator_sha256": str(primary.get("evaluator_sha256") or ""),
            "sample_submission": primary["sample_submission"],
            "configuration_suggestions": {}, "configuration_pins": {},
        },
    )
    ticket = Ticket(
        id=tid, run_id=run.id, agent_id="data", status="queued",
        input_format="typed", lane="held_out_test",
        iteration=int(source.iteration or 0), payload=payload,
        customization={}, inputs={}, summary="",
    )
    session.add(ticket)
    await session.commit()
    if enqueue:
        await queue_wakeup(
            session, agent_id="data", ticket_id=ticket.id,
            source="handoff", reason=f"preparing {len(missing)} held-out Test sets",
        )
    return ticket


async def _spawn_holdout_infer(
    session: AsyncSession, run: Run, source: Ticket, *, test_set_name: str = "",
    enqueue: bool = True,
) -> Ticket | None:
    """Measure the complete Test suite in one model-scoped GPU job."""
    from zevo.engine.run.wakeup import queue_wakeup

    suite = _heldout_test_sets(run)
    if not suite:
        return None
    missing = [
        item for item in suite
        if not item.get("public")
    ]
    if missing:
        # One deterministic Data ticket prepares the entire missing suite.
        await _spawn_holdout_data(session, run, source, enqueue=enqueue)
        return None

    iteration = int(source.iteration or 0)
    already = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run.id,
            Ticket.lane == "held_out_test",
            Ticket.agent_id == "inference",
        )
    )).scalars().all()
    primary = suite[0]
    duplicate = next((
        ticket for ticket in already
        if int(ticket.iteration or 0) == iteration
        and (ticket.payload or {}).get("model_source")
            == (source.payload or {}).get("model_source")
        and (ticket.payload or {}).get("base_model")
            == (source.payload or {}).get("base_model")
        and (ticket.payload or {}).get("test_set_name") == primary["name"]
    ), None)
    if duplicate is not None:
        return duplicate

    payload = dict(source.payload or {})
    configuration_pins = dict(payload.get("configuration_pins") or {})
    inference_mapping = dict(configuration_pins.get("inference_config") or {})
    inference_mapping["inference_query"] = primary["inference_query"]
    configuration_pins["inference_config"] = inference_mapping
    payload.update({
        "test_set_name": primary["name"],
        "scoring_set": primary["public"],
        "sample_submission": primary["sample_submission"],
        "configuration_suggestions": {},
        "configuration_pins": configuration_pins,
    })
    payload = validate_stored_payload(
        agent_id="inference", input_format="typed", payload=payload,
    )
    inputs = dict(source.inputs or {})
    inputs.pop("inference_config", None)
    inputs["shared_inference_config"] = _artifact_binding("inference_config", source)
    # Selecting Test-specific mappings/budgets does not require regenerating
    # the successful Validation implementation. Checkpoint measurements below
    # can override this with their own held-out baseline implementation.
    inputs["predict_script"] = _artifact_binding("script", source)
    inputs.pop("inference_data_profile", None)
    data_rows = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run.id,
            Ticket.lane == "held_out_test",
            Ticket.agent_id == "data",
            Ticket.status.in_(("succeeded", "degraded")),
        ).order_by(Ticket.created_at.desc())
    )).scalars().all()
    data_ticket = next((
        ticket for ticket in data_rows
        if (ticket.payload or {}).get("test_set_name") == primary["name"]
    ), None)
    if data_ticket is None:
        raise ValueError(
            f"Test set {primary['name']!r} has no prepared Data ticket"
        )
    inputs["inference_data_profile"] = _artifact_binding(
        "inference_data_profile", data_ticket,
    )

    if payload.get("model_source") == "checkpoint":
        from zevo.engine.run.remeasurement import is_unpublished_replay
        baseline = next((
            ticket for ticket in reversed(already)
            if not is_unpublished_replay(run, ticket)
            and (ticket.payload or {}).get("model_source") == "base_model"
            and (ticket.payload or {}).get("base_model") == payload.get("base_model")
            and (ticket.payload or {}).get("test_set_name") == primary["name"]
            and ticket.status in ("succeeded", "degraded")
        ), None)
        configuration_source = baseline or source
        inputs["inference_config"] = _artifact_binding(
            "inference_config", configuration_source,
        )
        inputs["predict_script"] = _artifact_binding(
            "script", configuration_source,
        )

    tid = f"holdout-infer-{run.id[:8]}-{len(already) + 1:03d}"
    ticket = Ticket(
        id=tid, run_id=run.id, agent_id="inference", status="queued",
        input_format="typed", lane="held_out_test", iteration=iteration,
        payload=payload, customization=dict(source.customization or {}),
        inputs=inputs, summary="",
    )
    session.add(ticket)
    await session.commit()
    if enqueue and ticket.status == "queued":
        await queue_wakeup(
            session, agent_id="inference", ticket_id=ticket.id,
            source="handoff",
            reason=(
                f"held-out Test suite measurement mirroring {source.id}"
            ),
        )
    return ticket


async def _spawn_holdout_eval(
    session: AsyncSession, run: Run, source: Ticket, *,
    test_set_name: str = "",
    predictions_product: WorkProduct | None = None,
    enqueue: bool = True,
    ticket_id: str = "",
    reuse_source_ticket: bool = False,
) -> Ticket | None:
    """Score held-out predictions with the Task's custom or built-in metric."""
    from zevo.engine.run.wakeup import queue_wakeup

    test_set_name = test_set_name or str(
        (source.payload or {}).get("test_set_name") or ""
    )
    item = _heldout_test_set(run, test_set_name)
    if item is None:
        return

    iteration = int(source.iteration or 0)
    existing_rows = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run.id,
            Ticket.lane == "held_out_test",
            Ticket.agent_id == "evaluation",
            ~Ticket.id.startswith("mid-eval-"), ~Ticket.id.startswith("mid-infer-"),
        )
    )).scalars().all()
    existing = next((
        ticket for ticket in sorted(existing_rows, key=lambda row: (row.created_at, row.id))
        if int(ticket.iteration or 0) == iteration
        and (reuse_source_ticket or str((ticket.payload or {}).get("test_set_name") or "")
            == test_set_name)
        and str(((ticket.inputs or {}).get("predictions") or {}).get(
            "source_ticket_id"
        ) or "") == source.id
    ), None)
    if existing is not None:
        return existing

    tid = ticket_id or await _next_evaluation_ticket_id(
        session, f"holdout-eval-{run.id[:8]}-")
    payload = validate_stored_payload(
        agent_id="evaluation",
        input_format="typed",
        payload={
            "test_set_name": test_set_name,
            "metric": item["metric"], "evaluation_config": ({"prediction_column": item["prediction_column"]}
                                  if item.get("prediction_column") else {}),
            "scoring_set": item["test_set"],
            "evaluation_script": str(item.get("evaluation_script") or ""),
            "evaluator_sha256": str(item.get("evaluator_sha256") or ""),
            "answer_fields": list(item["answer_fields"]),
            "sample_submission": item["sample_submission"],
            "code_execution_adapter": str(
                item.get("code_execution_adapter") or ""
            ),
        },
    )
    prediction_binding = (
        {
            "source_ticket_id": source.id,
            "artifact_role": "predictions",
            "work_product_id": predictions_product.id,
            "path": predictions_product.path,
        }
        if predictions_product is not None else
        {
            "source_ticket_id": source.id,
            "artifact_role": "predictions",
            "work_product_id": "",
            "path": "",
        }
    )
    ticket = Ticket(
        id=tid, run_id=run.id, agent_id="evaluation",
        status="queued", input_format="typed", lane="held_out_test",
        iteration=iteration,
        payload=payload,
        customization={},
        inputs={"predictions": prediction_binding},
        summary="",
    )
    session.add(ticket)
    await session.commit()
    if enqueue:
        await queue_wakeup(
            session, agent_id="evaluation", ticket_id=tid,
            source="handoff",
            reason=f"scoring held-out {test_set_name} predictions from {source.id}",
        )
    return ticket


async def _spawn_holdout_suite_evals(
    session: AsyncSession, run: Run, source: Ticket, *, enqueue: bool = True,
) -> list[Ticket]:
    """Score the completed Test suite in one deterministic Evaluation ticket."""
    products = (await session.execute(
        select(WorkProduct).where(
            WorkProduct.ticket_id == source.id,
            WorkProduct.role == "predictions",
        ).order_by(WorkProduct.created_at.asc())
    )).scalars().all()
    suite = _heldout_test_sets(run)
    if not suite:
        return []
    primary_name = str(suite[0].get("name") or "")
    product = next((
        candidate for candidate in products
        if str((candidate.meta or {}).get("suite_member_name") or "") == primary_name
    ), None)
    if product is None and len(suite) > 1:
        raise ValueError(
            f"held-out Inference suite did not register predictions for {primary_name!r}"
        )
    evaluation = await _spawn_holdout_eval(
        session, run, source, test_set_name=primary_name,
        predictions_product=product, enqueue=enqueue,
    )
    return [evaluation] if evaluation is not None else []


async def _record_holdout_score(
    session: AsyncSession, run: Run, ticket: Ticket, score: float,
    *, member_name: str = "", commit: bool = True,
    retained_component: dict[str, Any] | None = None,
    verified_test_contract: tuple[dict | None, dict | None] | None = None,
) -> None:
    """File one Test member, then publish the suite average once complete.

    `champion_test_score` deliberately tracks the iteration that wins on
    VALIDATION rather than the best test score seen. Reporting the maximum over
    test would be selecting on the test set one level up — the same mistake as
    letting the orchestrator see it, just made by the harness instead.
    """
    from zevo.db import ScoreEvent

    pred_binding = (ticket.inputs or {}).get("predictions") or {}
    infer_id = str(pred_binding.get("source_ticket_id") or "")
    heldout_infer = (await session.execute(
        select(Ticket).where(Ticket.id == infer_id)
    )).scalar_one_or_none() if infer_id else None
    iteration = int(heldout_infer.iteration if heldout_infer else ticket.iteration or 0)
    infer_payload = dict(heldout_infer.payload or {}) if heldout_infer else {}
    source = "baseline" if infer_payload.get("model_source") == "base_model" else "trained"
    base_model = str(infer_payload.get("base_model") or "")
    test_set_name = member_name or str(
        (ticket.payload or {}).get("test_set_name") or "test"
    )
    suite = _heldout_test_sets(run)
    suite_names = [str(item["name"]) for item in suite]
    if test_set_name not in suite_names:
        raise ValueError(f"Unknown held-out Test set {test_set_name!r}")

    # Evaluation tickets finish independently. Keep their private component
    # scores in the holdout snapshot and expose one factual Test point only
    # after the entire suite for this candidate has arrived.
    holdout = dict(run.holdout or {})
    all_results = dict(holdout.get("suite_results") or {})
    result_key = f"{source}|{iteration}|{base_model}"
    candidate_results = dict(all_results.get(result_key) or {})
    suite_item = next(item for item in suite if item["name"] == test_set_name)
    from zevo.engine.method.evaluation_identity import (
        snapshot_test_contract, inference_identity, complete_identity,
    )
    contract = holdout.get("evaluation_contract")
    # Bind comparison evidence to the exact frozen population and the realized
    # Inference configuration. Old runs/missing evidence stay incomparable.
    if verified_test_contract is None:
        current_contract = snapshot_test_contract(suite) if contract else None
    else:
        expected, current_contract = verified_test_contract
        if contract != expected:
            raise ValueError("Test contract changed after publication verification")
    if current_contract != contract:
        current_contract = None
    from zevo.engine.run.remeasurement import evaluation_prediction
    product = (await evaluation_prediction(session, run, ticket, test_set_name)
               if retained_component is None and infer_id else None)
    realized = inference_identity((product.meta or {}).get("configuration")) if product else None
    candidate_results[test_set_name] = {
        "score": float(score),
        "metric": str(
            suite_item.get("metric")
            if member_name else (ticket.payload or {}).get("metric")
            or suite_item.get("metric") or ""
        ),
        "metric_direction": str(suite_item.get("metric_direction") or "max"),
        "evaluation_ticket_id": ticket.id,
        "test_contract": current_contract,
        "inference_identity": realized,
        **({"prediction_work_product_id": product.id} if product else {}),
    }
    if retained_component is not None:
        from copy import deepcopy
        # Reused scores still describe the original evaluation/configuration.
        # In particular, missing legacy evidence must remain unknown rather
        # than being attributed to the new evaluation or today's contract.
        for field in ("evaluation_ticket_id", "prediction_work_product_id", "test_contract", "inference_identity"):
            candidate_results[test_set_name].pop(field, None)
            if field in retained_component:
                candidate_results[test_set_name][field] = deepcopy(retained_component[field])
    all_results[result_key] = candidate_results
    holdout["suite_results"] = all_results
    recorded = list(holdout.get("suite_recorded") or [])
    run.holdout = holdout
    if result_key in recorded:
        if commit:
            await session.commit()
        return
    if any(name not in candidate_results for name in suite_names):
        if commit:
            await session.commit()
        return

    component_scores = {
        name: float(candidate_results[name]["score"])
        for name in suite_names
    }
    component_metrics = {
        name: str(candidate_results[name]["metric"])
        for name in suite_names
    }
    component_directions = {
        name: str(candidate_results[name]["metric_direction"])
        for name in suite_names
    }
    score = sum(component_scores.values()) / len(component_scores)
    recorded.append(result_key)
    holdout["suite_recorded"] = recorded
    run.holdout = holdout
    session.add(ScoreEvent(
        run_id=run.id, iteration=iteration, split="test", source=source,
        score=float(score), metric_name=run.metric,
        extras={
            **({"evaluation_identity": identity} if (
                identity := complete_identity(contract, candidate_results)
            ) else {}),
            "aggregation": "unweighted_mean",
            "test_sets": {
                name: {
                    "score": component_scores[name],
                    "metric": candidate_results[name]["metric"],
                    "metric_direction": component_directions[name],
                }
                for name in suite_names
            },
        },
        notes=f"held-out Test suite completed by {ticket.id}",
    ))
    # Stamp it onto the matching history entry so the run's journal can show
    # the pair side by side. The orchestrator's copy of history is stripped of
    # this key on its way out (see _agent_history).
    # Copied, not mutated in place. `run.history` is a plain JSON column, so
    # SQLAlchemy decides whether to emit an UPDATE by comparing the new value
    # against the loaded one — and editing the loaded dicts changes both sides
    # at once, so the comparison finds them equal and the write is skipped.
    history = [dict(e) if isinstance(e, dict) else e for e in (run.history or [])]
    best_val: float | None = None
    best_test: float | None = None
    for entry in history:
        if not isinstance(entry, dict):
            continue
        if (
            int(entry.get("iteration", -1)) == iteration
            and entry.get("source") == source
        ):
            entry["test_score"] = float(score)
            entry["test_scores"] = dict(component_scores)
            entry["test_metrics"] = dict(component_metrics)
            entry["test_metric_directions"] = dict(component_directions)
        # The baseline gets its test score stamped but does not compete for
        # champion — same rule as run_metrics.baseline_and_best_test, or the
        # column and the boards it sorts disagree the moment training never
        # beats the untuned probe.
        if entry.get("source") == "baseline":
            continue
        raw_val = entry.get("score")
        raw_test = entry.get("test_score")
        if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
            continue
        if not isinstance(raw_test, (int, float)) or isinstance(raw_test, bool):
            continue
        val, test = float(raw_val), float(raw_test)
        if is_better(val, best_val, run.validation_metric_direction):
            best_val, best_test = val, test
    run.history = history
    _sync_best_validation_score(run)
    if best_test is not None:
        run.champion_test_score = best_test
    elif run.champion_test_score is None:
        # No validation score has been paired with a test score yet — the
        # baseline, usually. Show the one number we have rather than nothing.
        run.champion_test_score = float(score)
    if commit:
        await session.commit()


async def _record_validation_score(
    session: AsyncSession, run: Run, ticket: Ticket, score: float,
    *, components: dict[str, dict[str, Any]] | None = None,
    commit: bool = True,
) -> None:
    """File the score from an ordinary eval ticket as this run's validation point.

    The engine records both series. The two curves are comparable only if they
    are written from completed Evaluation outputs through one path, and a loop
    that could file its own scores could choose the ones it likes.
    """
    from zevo.db import ScoreEvent

    # Whether this was the untuned probe is a fact about the inference ticket
    # that produced the predictions, not about the eval ticket.
    pred_binding = (ticket.inputs or {}).get("predictions") or {}
    predictions_ticket_id = str(pred_binding.get("source_ticket_id") or "")
    source_infer = None
    if predictions_ticket_id:
        source_infer = (await session.execute(
            select(Ticket).where(Ticket.id == predictions_ticket_id)
        )).scalar_one_or_none()
    iteration = int(source_infer.iteration if source_infer else ticket.iteration or 0)
    infer_payload = dict(source_infer.payload or {}) if source_infer else {}
    source = "baseline" if infer_payload.get("model_source") == "base_model" else "trained"
    component_scores = {
        name: float(item["score"])
        for name, item in (components or {}).items()
    }
    component_metrics = {
        name: str(item.get("metric") or "")
        for name, item in (components or {}).items()
    }
    component_directions = {
        name: str(item.get("metric_direction") or "max")
        for name, item in (components or {}).items()
    }
    if components:
        # Registry may bind any Evaluation that measured the selected
        # checkpoint. Stamp the authoritative aggregate onto every component's
        # metrics WorkProduct so its meaning never depends on completion order
        # or on which suite member the finalization request references.
        evaluation_ticket_ids = {
            str(item.get("evaluation_ticket_id") or "")
            for item in components.values()
            if str(item.get("evaluation_ticket_id") or "")
        }
        products = (await session.execute(
            select(WorkProduct).where(
                WorkProduct.ticket_id.in_(evaluation_ticket_ids),
                WorkProduct.role == "metrics",
            ).order_by(WorkProduct.created_at.desc())
        )).scalars().all() if evaluation_ticket_ids else []
        aggregate_document = {
            "score": float(score),
            "metric": run.validation_metric,
            "aggregation": "unweighted_mean",
            "validation_sets": {
                name: {
                    "score": component_scores[name],
                    "metric": component_metrics[name],
                    "metric_direction": str(item.get("metric_direction") or "max"),
                }
                for name, item in components.items()
            },
        }
        for product in products:
            if not str(product.path or ""):
                continue
            try:
                Path(product.path).write_text(
                    json.dumps(aggregate_document, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                product.meta = dict(aggregate_document)
            except OSError as exc:
                raise ValueError(
                    f"could not persist aggregate Validation metrics: {exc}"
                ) from exc

    session.add(ScoreEvent(
        run_id=run.id, iteration=iteration, split="validation",
        source=source,
        score=float(score), metric_name=run.validation_metric,
        extras=(
            {
                "aggregation": "unweighted_mean",
                "validation_sets": {
                    name: {
                        "score": component_scores[name],
                        "metric": component_metrics[name],
                        "metric_direction": component_directions[name],
                    }
                    for name in component_scores
                },
            }
            if components else {}
        ),
        notes=(
            f"validation suite completed by {ticket.id}"
            if components else f"validation score from {ticket.id}"
        ),
    ))

    # The chart and journal are factual views of measurements the engine has
    # already recorded. Build their row here instead of relying on the
    # supervisor to repeat the score in a separate PATCH.
    base_model = str((source_infer.payload or {}).get("base_model") or "") if source_infer else ""
    training_method = ""
    method_ids: list[str] = []
    training_diagnostics: dict[str, Any] | None = None
    generation_termination: dict[str, Any] | None = None
    if source_infer is not None:
        inference_product = (await session.execute(
            select(WorkProduct).where(
                WorkProduct.ticket_id == source_infer.id,
                WorkProduct.role == "predictions",
            ).order_by(WorkProduct.created_at.desc()).limit(1)
        )).scalar_one_or_none()
        raw_termination = (
            (inference_product.meta or {}).get("generation_termination")
            if inference_product is not None
            else None
        )
        if isinstance(raw_termination, dict):
            generation_termination = dict(raw_termination)
    if source_infer is not None and source == "trained":
        checkpoint = (source_infer.inputs or {}).get("checkpoint") or {}
        train_id = str(checkpoint.get("source_ticket_id") or "")
        train_ticket = None
        if train_id:
            train_ticket = (await session.execute(
                select(Ticket).where(Ticket.id == train_id)
            )).scalar_one_or_none()
        if train_ticket is not None:
            checkpoint_products = (await session.execute(
                select(WorkProduct).where(
                    WorkProduct.ticket_id == train_ticket.id,
                    WorkProduct.role == "checkpoint",
                ).order_by(WorkProduct.created_at.desc())
            )).scalars().all()
            selected_product_id = str(checkpoint.get("work_product_id") or "")
            checkpoint_product = next((
                product for product in checkpoint_products
                if selected_product_id and product.id == selected_product_id
            ), None)
            if checkpoint_product is None:
                checkpoint_product = next((
                    product for product in checkpoint_products
                    if (product.meta or {}).get("checkpoint_kind") == "final"
                ), checkpoint_products[0] if checkpoint_products else None)
            checkpoint_meta = (
                dict(checkpoint_product.meta or {}) if checkpoint_product else {}
            )
            raw_diagnostics = checkpoint_meta.get("training_diagnostics")
            if isinstance(raw_diagnostics, dict):
                training_diagnostics = dict(raw_diagnostics)
            training_method = str(
                checkpoint_meta.get("training_method")
                or (train_ticket.payload or {}).get("training_method_pin")
                or ""
            )
            training_data = (train_ticket.inputs or {}).get("training_dataset") or {}
            data_id = str(training_data.get("source_ticket_id") or "")
            if data_id:
                data_ticket = (await session.execute(
                    select(Ticket).where(Ticket.id == data_id)
                )).scalar_one_or_none()
                if data_ticket is not None:
                    # Journal the validated recipe metadata attached to the
                    # actual dataset artifact, never a second Result echo.
                    data_product = (await session.execute(
                        select(WorkProduct).where(
                            WorkProduct.ticket_id == data_id,
                            WorkProduct.role == "training_dataset",
                        ).order_by(WorkProduct.created_at.desc()).limit(1)
                    )).scalar_one_or_none()
                    if data_product is not None:
                        method_ids = list(
                            (data_product.meta or {}).get("method_ids") or []
                        )

    test_score = (await session.execute(
        select(ScoreEvent.score).where(
            ScoreEvent.run_id == run.id,
            ScoreEvent.iteration == iteration,
            ScoreEvent.split == "test",
            ScoreEvent.source == source,
        ).order_by(ScoreEvent.ts.desc()).limit(1)
    )).scalar_one_or_none()
    run.history = upsert_history_fact(
        run.history,
        iteration=iteration,
        source=source,
        score=float(score),
        base_model=base_model,
        training_method=training_method,
        method_ids=method_ids,
        test_score=float(test_score) if test_score is not None else None,
        training_diagnostics=training_diagnostics,
        generation_termination=generation_termination,
    )
    if components:
        history = [
            dict(entry) if isinstance(entry, dict) else entry
            for entry in (run.history or [])
        ]
        for entry in history:
            if not isinstance(entry, dict):
                continue
            if (
                int(entry.get("iteration", -1)) == iteration
                and entry.get("source") == source
            ):
                entry["validation_scores"] = component_scores
                entry["validation_metrics"] = component_metrics
                entry["validation_metric_directions"] = component_directions
        run.history = history
    _sync_best_validation_score(run)
    if source == "baseline" and base_model:
        lineages = dict(run.model_lineages or {})
        lineage = dict(lineages.get(base_model) or {"base_model": base_model})
        lineage["baseline_validation_score"] = float(score)
        lineages[base_model] = lineage
        run.model_lineages = lineages
    elif source == "trained" and iteration > 0:
        # A trained iteration is complete when its authoritative Validation
        # measurement lands. Registry is a separate once-per-Run finalization
        # stage and therefore cannot be the loop counter.
        run.iterations_completed = max(
            int(run.iterations_completed or 0), iteration,
        )
    _baseline_test, champion_test = baseline_and_best_test(
        run.history, run.validation_metric_direction
    )
    if champion_test is not None:
        run.champion_test_score = champion_test
    if commit:
        await session.commit()


async def _record_validation_component(
    session: AsyncSession, run: Run, ticket: Ticket, score: float,
    *, member_name: str = "",
) -> tuple[bool, Ticket | None]:
    """Record a component and publish exactly one suite-average point.

    Returns ``(complete, source_inference)``. Until complete, neither Run
    history nor ScoreEvent receives a model-selection number.
    """
    # Serialize even direct/replayed component deliveries, not just the
    # caller that already locked the Run. Refresh the committed JSON snapshot.
    run = (await session.execute(
        select(Run).where(Run.id == run.id).with_for_update()
        .execution_options(populate_existing=True)
    )).scalar_one()
    suite = _validation_sets(run)
    if len(suite) <= 1:
        await _record_validation_score(session, run, ticket, score)
        binding = (ticket.inputs or {}).get("predictions") or {}
        source = await session.get(
            Ticket, str(binding.get("source_ticket_id") or "")
        )
        return True, source

    binding = (ticket.inputs or {}).get("predictions") or {}
    source_id = str(binding.get("source_ticket_id") or "")
    source_infer = await session.get(Ticket, source_id) if source_id else None
    iteration = int(
        source_infer.iteration if source_infer is not None else ticket.iteration or 0
    )
    source_payload = dict(source_infer.payload or {}) if source_infer else {}
    source_kind = (
        "baseline" if source_payload.get("model_source") == "base_model" else "trained"
    )
    base_model = str(source_payload.get("base_model") or "")
    name = member_name or _validation_member_name(ticket) or str(
        suite[0].get("name") or "validation"
    )
    names = [str(item.get("name") or "") for item in suite]
    if name not in names:
        raise ValueError(f"Unknown Validation suite member {name!r}")

    holdout = dict(run.holdout or {})
    all_results = dict(holdout.get("validation_suite_results") or {})
    result_key = f"{source_kind}|{iteration}|{base_model}"
    recorded = list(holdout.get("validation_suite_recorded") or [])
    if result_key in recorded:
        return True, source_infer
    candidate = dict(all_results.get(result_key) or {})
    item = next(member for member in suite if member.get("name") == name)
    candidate[name] = {
        "score": float(score),
        "metric": str(
            item.get("metric") if member_name
            else (ticket.payload or {}).get("metric") or item.get("metric") or ""
        ),
        "metric_direction": str(item.get("metric_direction") or "max"),
        "evaluation_ticket_id": ticket.id,
    }
    all_results[result_key] = candidate
    holdout["validation_suite_results"] = all_results
    run.holdout = holdout
    if any(member_name not in candidate for member_name in names):
        await session.commit()
        return False, source_infer

    aggregate = sum(float(candidate[member_name]["score"]) for member_name in names) / len(names)
    recorded.append(result_key)
    holdout["validation_suite_recorded"] = recorded
    run.holdout = holdout
    try:
        # The completion marker, event, journal and iteration counter have one
        # commit boundary. An artifact or database failure leaves retryable
        # component state instead of a marker for a score never published.
        await _record_validation_score(
            session, run, ticket, aggregate,
            components={member_name: candidate[member_name] for member_name in names},
            commit=False,
        )
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    return True, source_infer


async def _advance_measurements(
    session: AsyncSession, tk: Ticket, score: float | None,
    result: BaseModel | None = None,
) -> None:
    """Record what this ticket measured, and move the held-out lane one hop."""
    from zevo.engine.run.adaptive_training import is_checkpoint_stage
    if is_checkpoint_stage(tk):
        return
    from zevo.db import Run as _Run

    # Validation Evaluation, held-out Evaluation, and the Orchestrator Journal
    # can finish almost together. Run.history is one JSON value, so ordinary
    # read/modify/write transactions can overwrite each other and leave a
    # ScoreEvent whose Journal row vanished. Serialize those writers on the Run
    # row; each one then merges against the latest committed history.
    run = (await session.execute(
        select(_Run).where(_Run.id == tk.run_id).with_for_update()
    )).scalar_one_or_none()
    if run is None:
        return
    await session.refresh(run)
    if run.status in TERMINAL_RUN_STATUSES:
        return
    if tk.status not in ("succeeded", "degraded"):
        return  # a failed measurement leaves a gap in the curve, not a wrong point

    is_held_out_test = tk.lane == "held_out_test"
    if tk.agent_id == "data":
        # Both lanes start here: the data agent is what turns a scoring set into
        # something inference can be handed.
        if result is not None:
            await _record_prepared_scoring_data(session, run, tk, result)
        if is_held_out_test:
            # The copy job finished after the inference it was meant to mirror
            # — pick that one back up, or the lane stalls until the next
            # iteration produces another.
            latest = (await session.execute(
                select(Ticket).where(
                    Ticket.run_id == run.id,
                    Ticket.agent_id == "inference",
                    ~Ticket.id.startswith("mid-infer-"),
                    Ticket.lane == "optimization",
                    Ticket.iteration == int(tk.iteration or 0),
                    Ticket.status.in_(("succeeded", "degraded")),
                ).order_by(Ticket.created_at.desc()).limit(1)
            )).scalar_one_or_none()
            if latest is not None:
                await _spawn_holdout_infer(
                    session,
                    run,
                    latest,
                    test_set_name=str((tk.payload or {}).get("test_set_name") or ""),
                )
    elif (
        not is_held_out_test
        and tk.agent_id == "inference"
        and _is_validation_suite_mirror(tk)
    ):
        await _spawn_validation_eval(session, run, tk)
    elif score is not None and not is_held_out_test and tk.agent_id == "evaluation":
        suite_results = (
            result.suite_members if isinstance(result, EvaluationResult) else []
        )
        if suite_results:
            complete = False
            source = None
            for member in suite_results:
                complete, source = await _record_validation_component(
                    session, run, tk, member.score, member_name=member.name,
                )
        else:
            complete, source = await _record_validation_component(
                session, run, tk, score,
            )
        if complete:
            # Strict order: the complete Validation suite lands first. Only
            # then does the engine start the private held-out mirror for the
            # exact candidate that produced those predictions.
            if source is not None and source.agent_id == "inference":
                await _spawn_holdout_infer(session, run, source)
        elif not suite_results and not _is_validation_suite_mirror(tk):
            # The ordinary pipeline Evaluation is the primary member. The
            # remaining members are engine-created mirrors and deliberately do
            # not require one Orchestrator decision per benchmark.
            if source is not None and source.agent_id == "inference":
                await _spawn_validation_suite_evals(session, run, source)
    elif is_held_out_test and tk.agent_id == "inference":
        await _spawn_holdout_suite_evals(session, run, tk)
    elif score is not None and is_held_out_test and tk.agent_id == "evaluation":
        suite_results = (
            result.suite_members if isinstance(result, EvaluationResult) else []
        )
        if suite_results:
            for member in suite_results:
                await _record_holdout_score(
                    session, run, tk, member.score, member_name=member.name,
                )
        else:
            await _record_holdout_score(session, run, tk, score)


def _agent_history(history: list) -> list:
    """The run's history with the held-out numbers taken back out.

    The orchestrator reads its own past iterations to decide the next one. It
    may read what it scored on validation; it may not read what those choices
    turned out to be worth on the test set, or the loop would be selecting on
    the test set through its own journal.
    """
    out = []
    for entry in history or []:
        if isinstance(entry, dict):
            out.append({
                k: v for k, v in entry.items()
                if k not in (
                    "test_score", "test_scores", "test_metrics",
                    "test_metric_directions", "notes",
                )
            })
        else:
            out.append(entry)
    return out


async def _holdout_settled(session: AsyncSession, run_id: str) -> bool:
    """Whether private Test work has settled, for reporting and run cleanup.

    Validation decisions do not wait for Test. Its tickets retain their own
    candidate/iteration bindings while optimization moves to the next round.
    """
    from zevo.engine.run.remeasurement import pending as pending_remeasurement
    run = await session.get(Run, run_id, populate_existing=True)
    if run is not None and pending_remeasurement(run):
        return False  # Successful individual tickets do not settle an unpublished cohort.
    pending = (await session.execute(
        select(func.count()).select_from(Ticket).where(
            Ticket.run_id == run_id,
            Ticket.lane == "held_out_test",
            Ticket.status.in_(("queued", "running", "repairing", "awaiting_input", "waiting_external")),
        )
    )).scalar_one()
    return int(pending or 0) == 0


async def _validation_suite_pending(session: AsyncSession, run_id: str) -> bool:
    """Whether an engine-created Validation-suite mirror is still active."""
    rows = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run_id,
            Ticket.lane == "optimization",
            Ticket.agent_id.in_(("inference", "evaluation")),
            Ticket.status.in_((
                "queued", "running", "repairing", "awaiting_input", "waiting_external",
            )),
        )
    )).scalars().all()
    return any(_is_validation_suite_mirror(ticket) for ticket in rows)


async def _has_deferred_evaluation(session: AsyncSession, run_id: str) -> bool:
    row = (await session.execute(
        select(Ticket.id).where(
            Ticket.run_id == run_id,
            Ticket.lane == "optimization",
            Ticket.agent_id == "evaluation",
            ~Ticket.id.startswith("mid-eval-"), ~Ticket.id.startswith("mid-infer-"),
            Ticket.supervisor_wake_deferred.is_(True),
        ).limit(1)
    )).scalar_one_or_none()
    return row is not None


async def _clear_deferred_evaluations(
    session: AsyncSession, run_id: str,
) -> None:
    rows = (await session.execute(
        select(Ticket).where(
            Ticket.run_id == run_id,
            Ticket.lane == "optimization",
            Ticket.agent_id == "evaluation",
            ~Ticket.id.startswith("mid-eval-"), ~Ticket.id.startswith("mid-infer-"),
            Ticket.supervisor_wake_deferred.is_(True),
        )
    )).scalars().all()
    if not rows:
        return
    for ticket in rows:
        ticket.supervisor_wake_deferred = False
    await session.commit()


async def _wake_after_measurement(session: AsyncSession, child: Ticket) -> None:
    """Advance only a complete optimization frontier, independently of Test."""
    if child.lane == "held_out_test":
        return
    if await _validation_suite_pending(session, child.run_id):
        # This flag only belongs to unfinished Validation suites. Test must
        # never release it, including flags left behind by older deployments.
        if child.agent_id == "evaluation" and not await _has_deferred_evaluation(session, child.run_id):
            child.supervisor_wake_deferred = True
            await session.commit()
        return
    await _clear_deferred_evaluations(session, child.run_id)
    completion_key = ""
    if child.agent_id == "evaluation" and child.status in ("succeeded", "degraded"):
        run = await session.get(Run, child.run_id)
        source_id = str(((child.inputs or {}).get("predictions") or {}).get("source_ticket_id") or "")
        source = await session.get(Ticket, source_id) if source_id else None
        if run is not None and source is not None and len(_validation_sets(run)) > 1:
            payload = source.payload or {}
            kind = "baseline" if payload.get("model_source") == "base_model" else "trained"
            key = f"{kind}|{int(source.iteration or 0)}|{payload.get('base_model') or ''}"
            holdout = run.holdout or {}
            if key in holdout.get("validation_suite_recorded", []):
                # Concurrent/late component completions describe one published
                # suite, not independent decisions. Revisions use _handoff's
                # explicit measurement-batch key instead.
                import hashlib
                components = holdout.get("validation_suite_results", {}).get(key, {})
                identity = sorted((name, item.get("evaluation_ticket_id"))
                                  for name, item in components.items())
                digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
                completion_key = f"validation-suite:{key}:{digest}"
    await _maybe_wake_supervisor(session, child, completion_key=completion_key)


async def _release_emitted_child(
    session: AsyncSession,
    *,
    supervisor: Ticket,
    output: BaseModel | None,
    heartbeat_id: str,
) -> None:
    """Wake an emitted child only after its supervisor heartbeat is complete."""
    if (
        supervisor.status not in ("succeeded", "degraded")
        or not isinstance(output, SupervisorAction)
        or output.action != "emit_ticket"
    ):
        return

    owning_run = await session.get(Run, supervisor.run_id)
    if owning_run is None:
        return
    await session.refresh(owning_run)
    if owning_run.status in TERMINAL_RUN_STATUSES:
        return

    child = await session.get(Ticket, output.child_ticket_id)
    if (
        child is None
        or child.run_id != supervisor.run_id
        or child.agent_id == "orchestrator"
    ):
        session.add(TicketNotice(
            ticket_id=supervisor.id,
            code="supervisor.child_handoff_invalid",
            severity="error",
            body=(
                "The validated SupervisorAction did not identify a specialist "
                f"Ticket in this Run: `{output.child_ticket_id}`."
            ),
        ))
        await session.commit()
        return

    wait_notice = (await session.execute(
        select(TicketNotice).where(
            TicketNotice.ticket_id == child.id,
            TicketNotice.code == "ticket.awaiting_supervisor_completion",
        ).order_by(TicketNotice.created_at.desc()).limit(1)
    )).scalar_one_or_none()
    if wait_notice is not None:
        # queue_wakeup commits this notice mutation and the wakeup together.
        # The scheduler's orphan recovery therefore sees either "still
        # waiting" or a real wakeup, never an unprotected gap between them.
        wait_notice.code = "ticket.supervisor_handoff_released"
        wait_notice.body = (
            f"Orchestrator heartbeat `{heartbeat_id}` completed and released "
            "this Ticket for execution."
        )

    # A child may already be terminal after manual intervention, or running
    # when a mixed-version deployment is being drained.  Never manufacture a
    # second activation in either case.  queue_wakeup itself coalesces any
    # already-queued signal for the normal case.
    if child.status != "queued":
        if wait_notice is not None:
            await session.commit()
        return

    from zevo.engine.run.wakeup import queue_wakeup
    await queue_wakeup(
        session,
        agent_id=child.agent_id,
        ticket_id=child.id,
        source="handoff",
        trigger_detail=f"supervisor_heartbeat:{heartbeat_id}",
        reason=(
            f"orchestrator heartbeat {heartbeat_id} completed and emitted "
            f"child ticket {child.id}"
        ),
    )


async def _maybe_wake_supervisor(
    session: AsyncSession, child: Ticket, *, completion_key: str = "",
) -> None:
    """Wake once per optimization completion; private Test never drives it."""
    # A supervisor failure must stop when its bounded repair stops. Treating
    # that same Ticket as a completed child requeues it outside the repair cap.
    if child.agent_id == "orchestrator" or child.lane == "held_out_test":
        return
    from zevo.engine.run.resource_recovery import is_recovery_infrastructure
    if await is_recovery_infrastructure(session, child):
        return
    from zevo.engine.run.adaptive_training import is_checkpoint_stage
    if is_checkpoint_stage(child):
        return
    from zevo.db import Run
    from zevo.engine.run.wakeup import queue_wakeup
    run = (await session.execute(
        select(Run).where(Run.id == child.run_id).with_for_update()
    )).scalar_one_or_none()
    if run is None or not run.supervisor_ticket_id:
        return
    # Re-read before trusting the status. This session loaded `run` when the
    # heartbeat STARTED, and a long stage runs for many minutes — a cancel in
    # the meantime is invisible to the in-memory copy. That is how a cancelled
    # run kept going: the stage was killed, the guard below read a stale
    # "running", and the supervisor was woken to plan the next step.
    await session.refresh(run)
    from zevo.engine.run.remeasurement import pending
    if pending(run, "optimization"):
        return
    if run.status in TERMINAL_RUN_STATUSES:
        return  # run is terminal (incl. user-cancelled) — don't keep poking
    # Same for the child: a ticket the user cancelled is not a completion to
    # react to, whatever exit code killing it produced.
    if child.status == "cancelled":
        return
    # An auto Run has no scoring contract until scoping settles it. Nothing the
    # Orchestrator plans can be stamped before then (Data needs the settled
    # Validation set), so it is never woken early; settlement creates and
    # queues the supervisor itself (zevo.engine.run.scoping).
    if not bool(getattr(run, "scoring_settled", True)):
        return
    # The orchestrator is ONE agent with ONE ticket for the whole run. Every
    # supervisor wake — across every Zevo model-improvement loop — re-runs that single
    # `orchestrate-<run>-001` ticket (a fresh heartbeat each child completion),
    # so all its heartbeats and emitted children live under one work order.
    # `iteration` = the loop we're in. It bumps when Validation Evaluation
    # records a trained candidate. Final Registry runs once after the loop and
    # is not an iteration counter.
    # Serialize on the Run until queue_wakeup commits the event and refreshed
    # supervisor payload together. A retry after the original wake has already
    # completed must not create another decision for the same completion.
    from zevo.db import AgentWakeupRequest, HeartbeatRun
    if not completion_key:
        activation = (await session.execute(
            select(HeartbeatRun.id).where(HeartbeatRun.ticket_id == child.id)
            .order_by(HeartbeatRun.started_at.desc(), HeartbeatRun.id.desc()).limit(1)
        )).scalar_one_or_none()
        completion_key = f"{child.id}:{activation or 'no-activation'}:{child.status}"
    handled = (await session.execute(select(AgentWakeupRequest.id).where(
        AgentWakeupRequest.ticket_id == run.supervisor_ticket_id,
        AgentWakeupRequest.payload["optimization_completion_key"].as_string() == completion_key,
        AgentWakeupRequest.status.in_(("queued", "running", "completed", "coalesced")),
    ).limit(1))).scalar_one_or_none()
    if handled is not None:
        return
    iteration = _current_iteration(run)
    sup_id = f"orchestrate-{run.id[:8]}-001"
    trigger = {
        "type": "ticket_completed",
        "ticket_id": child.id,
        "agent_id": child.agent_id,
        "status": child.status,
    }
    runtime = {
        "gpu_provider": run.gpu_provider or "instance",
        "gpu_allocation_mode": getattr(run, "gpu_allocation_mode", None) or "per_stage",
        "num_gpus": _num_gpus(run),
        "generation_backend": run.generation_backend,
        "adaptive_mid_training_evaluation": bool((run.lifecycle or {}).get("adaptive_mid_training_evaluation")),
        "validation_generation_reports": validation_generation_reports(run),
        "adaptive_checkpoints": checkpoint_orchestration_context(run),
        "adaptive_training_requests": list((run.lifecycle or {}).get("adaptive_training_requests", {}).values()),
        "max_queue_wait_hours": float(run.max_queue_wait_hours or 0.0),
    }
    existing = (await session.execute(select(Ticket).where(Ticket.id == sup_id))).scalar_one_or_none()
    if existing is None:
        # Defensive repair: recreate the stable supervisor if it is absent.
        # The rebuilt payload goes through the same stored-payload contract as
        # an API-created one — an engine-written supervisor ticket that a later
        # rerun would 422 on is worse than failing loudly here.
        from zevo.contracts.tickets import validate_stored_payload
        from zevo.engine.cost.budget import snapshot_for_run

        prev = (await session.execute(
            select(Ticket).where(Ticket.id == run.supervisor_ticket_id)
        )).scalar_one_or_none()
        prev_payload = prev.payload if prev is not None and isinstance(prev.payload, dict) else {}
        user_request = prev_payload.get("user_request") or {}
        if not user_request:
            # The original request is gone with the old ticket; rebuild the
            # minimum valid one from what the Run itself records. '' means
            # "not specified" throughout UserRequest. The test_* fields stay
            # BLANK on purpose — run creation blanks them before the
            # orchestrator ever sees the request (see _settle_splits), and
            # that blanking preserves the Agent API boundary. A repair path
            # must not hand the loop the private path through its payload.
            user_request = {
                "task_objective": run.task_objective,
                "metric": run.validation_metric,
                "metric_direction": run.validation_metric_direction,
                "validation_metric_type": "builtin",
                "validation_metric": run.validation_metric,
                "validation_metric_direction": run.validation_metric_direction,
                "validation_evaluation_script": "",
                "validation_evaluator_sha256": "",
                "training_method": "", "dataset": "", "data_query": "",
                "base_model": "",
                "test_set": "",
                "test_sample_submission": "",
                "metric_type": "builtin",
                "evaluation_script": "",
                "evaluator_sha256": "",
                "constraints": [],
            }
        snap = await snapshot_for_run(session, run.id)
        budget = {
            "max_cost_usd": max(0.0, snap.max_cost_usd),
            "spent_usd": max(0.0, snap.spent_usd),
            "remaining_usd": max(0.0, snap.remaining_usd),
            "projected_next_iteration_usd": max(
                0.0, snap.projected_next_iteration_usd,
            ),
            "can_afford_next_iteration": snap.can_afford_next_iteration,
            "projection_basis": snap.projection_basis,
            "max_runtime_hours": max(0.0, snap.max_runtime_hours),
            "max_queue_wait_hours": max(0.0, snap.max_queue_wait_hours),
            "queue_wait_hours": max(0.0, snap.queue_wait_hours),
            "elapsed_runtime_hours": max(0.0, snap.elapsed_runtime_hours),
            "remaining_runtime_hours": max(0.0, snap.remaining_runtime_hours),
            "over_time_limit": snap.over_time_limit,
            "projected_next_iteration_hours": max(
                0.0, snap.projected_next_iteration_hours,
            ),
            "can_finish_next_iteration_in_time": snap.can_finish_next_iteration_in_time,
            "runtime_projection_basis": snap.runtime_projection_basis,
        }
        payload = validate_stored_payload(
            agent_id="orchestrator", input_format="typed",
            payload={
                "task_objective": run.task_objective,
                "agent_objective": run.agent_objective,
                "user_request": user_request,
                "trigger": trigger,
                # Snapshot the perf log of past iterations at this iteration's
                # start, minus the held-out numbers it must not tune on.
                "history": _agent_history(run.history or []),
                # Carry the Run mode and per-Agent customizations on every wake.
                "mode": run.mode,
                "customizations": run.customizations or {},
                "runtime": runtime,
                "validation_rows": int((run.holdout or {}).get("validation_rows", 0) or 0),
                "budget": budget,
                "dataset_profile": prev_payload.get("dataset_profile", {}) or {},
            },
        )
        session.add(Ticket(
            id=sup_id, run_id=run.id, agent_id="orchestrator",
            status="queued", input_format="typed", lane="optimization",
            iteration=iteration,
            payload=payload,
            customization={}, inputs={},
            summary=(
                f"supervisor · {'baseline (iteration 0)' if iteration == 0 else f'iteration {iteration}'}"
                f" (after {child.id})"
            ),
        ))
    else:
        # Re-run the single supervisor ticket (fresh heartbeat). Refresh the
        # history snapshot so this wake sees current run state. The loop number
        # stays on the Ticket envelope.
        p = dict(existing.payload or {})
        p["trigger"] = trigger
        p["history"] = _agent_history(run.history or [])
        p["task_objective"] = run.task_objective
        p["agent_objective"] = run.agent_objective
        p["mode"] = run.mode
        p["customizations"] = run.customizations or {}
        p["runtime"] = runtime
        p["validation_rows"] = int((run.holdout or {}).get("validation_rows", 0) or 0)
        from zevo.engine.cost.budget import snapshot_for_run
        snap = await snapshot_for_run(session, run.id)
        p["budget"] = {
            "max_cost_usd": max(0.0, snap.max_cost_usd),
            "spent_usd": max(0.0, snap.spent_usd),
            "remaining_usd": max(0.0, snap.remaining_usd),
            "projected_next_iteration_usd": max(
                0.0, snap.projected_next_iteration_usd,
            ),
            "can_afford_next_iteration": snap.can_afford_next_iteration,
            "projection_basis": snap.projection_basis,
            "max_runtime_hours": max(0.0, snap.max_runtime_hours),
            "max_queue_wait_hours": max(0.0, snap.max_queue_wait_hours),
            "queue_wait_hours": max(0.0, snap.queue_wait_hours),
            "elapsed_runtime_hours": max(0.0, snap.elapsed_runtime_hours),
            "remaining_runtime_hours": max(0.0, snap.remaining_runtime_hours),
            "over_time_limit": snap.over_time_limit,
            "projected_next_iteration_hours": max(
                0.0, snap.projected_next_iteration_hours,
            ),
            "can_finish_next_iteration_in_time": snap.can_finish_next_iteration_in_time,
            "runtime_projection_basis": snap.runtime_projection_basis,
        }
        existing.payload = p
        existing.status = "queued"
        existing.iteration = iteration
        existing.summary = (
            f"supervisor · {'baseline (iteration 0)' if iteration == 0 else f'iteration {iteration}'}"
            f" (re-woken after {child.id})"
        )
    run.supervisor_ticket_id = sup_id
    await queue_wakeup(
        session, agent_id="orchestrator", ticket_id=sup_id,
        source="handoff",
        reason=f"child ticket {child.id} finished ({child.status})",
        payload={"optimization_completion_key": completion_key, "orchestration_trigger": trigger},
    )


def _unique_work_products(
    items: list[tuple[str, str, dict]],
) -> list[tuple[str, str, dict]]:
    """Drop repeats of the same (path, role), keeping first-seen order.

    One file may legitimately carry two roles. Since validation isolation the
    Data result names the frozen validation population as both
    `validation_source` and `validation_dataset` (runner: "the frozen raw
    scoring population"); de-duplicating by path alone dropped whichever role
    came second, so no Train Ticket could ever bind `validation_dataset` and
    every run halted at Train 1 (run 77b4ad61).
    """
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, dict]] = []
    for path, role, meta in items:
        if not path or (path, role) in seen:
            continue
        seen.add((path, role))
        out.append((path, role, meta))
    return out


def _role_for(agent_id: str) -> str:
    return {
        "data":            "training_dataset",
        "infrastructure":  "device_info",
        "train":      "checkpoint",
        "inference":       "predictions",
        "evaluation":      "metrics",
        "registry":  "registry_entry",
    }.get(agent_id, "artifact")
