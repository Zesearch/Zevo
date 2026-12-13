"""Remote-first materialization for all training-data sources.

The scheduler is the control plane: it stores a small, immutable package that
names the pinned source, preparation program, and hidden scoring fingerprints.
The assigned training host is the data plane: it downloads, inspects,
normalizes, decontaminates, and retains the actual JSONL dataset in a durable
Run/data-intent directory shared by exact retries. Hugging Face's reusable raw downloads remain in a
separate source cache. Only a compact receipt is copied back.

Data uploads this one file beside its preparation script, so the remote host
does not need the Zevo package installed. The host must provide Pydantic (for
the closed package/receipt schemas) plus the dependencies used by the generated
preparation script.
"""
from __future__ import annotations

import argparse
import collections
import re
import unicodedata
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


_SHA256_PATTERN = r"^[0-9a-f]{64}$"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RemoteHuggingFaceSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str = Field("huggingface", pattern=r"^huggingface$")
    dataset_id: str = Field(min_length=3, pattern=r"^[^/\s]+/[^/\s]+$")
    revision: str = Field(
        min_length=1,
        description=(
            "Resolved immutable Hub commit/revision. Never leave this as an "
            "implicit moving default."
        ),
    )
    config: str = ""
    split: str = Field(min_length=1)


class RemotePreparedSource(BaseModel):
    """Non-Hub source prepared on the assigned host."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["file", "acquired", "synthetic"]
    identity: str = Field(min_length=1)
    revision: str = Field(
        min_length=1,
        description="Pinned source version or reproducible generation recipe identity.",
    )
    source_sha256: str = Field("", pattern=r"^(?:|[0-9a-f]{64})$")
    remote_path: str = ""

    @model_validator(mode="after")
    def validate_file(self) -> "RemotePreparedSource":
        if self.kind == "file":
            if not self.source_sha256:
                raise ValueError("file source requires lowercase SHA-256")
            if not self.remote_path.startswith("/"):
                raise ValueError("file source requires an absolute remote_path")
        return self


RemoteSource = RemoteHuggingFaceSource | RemotePreparedSource


def validate_source_selection(
    spec: "RemoteDatasetSpec", *, dataset_id: str = "",
    dataset_split: str = "train", dataset_config: str = "",
    source_identity: str = "", source_fingerprint: str = "",
) -> None:
    source = spec.source
    if source_fingerprint:
        if not isinstance(source, RemotePreparedSource) or source.kind != "file":
            raise ValueError("uploaded source requires a file source spec")
        if source.source_sha256 != source_fingerprint or source.identity != source_identity:
            raise ValueError("remote file source differs from the work order")
    elif dataset_id:
        if not isinstance(source, RemoteHuggingFaceSource):
            raise ValueError("pinned Hub source requires a Hugging Face spec")
        if (source.dataset_id, source.split, source.config) != (dataset_id, dataset_split, dataset_config):
            raise ValueError("remote dataset spec differs from the work order")
    # Discovery resolves its actual source remotely. Recipe identity still binds
    # it to the original work order, and the spec binds its realized provenance.


class RemoteDatasetSpec(BaseModel):
    """Data-authored, answer-blind plan for remote training-data materialization."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(1, ge=1, le=1)
    source: RemoteSource
    training_method: str = Field(min_length=1)
    method_format: str = Field(min_length=1)
    output_format: str = Field("jsonl", pattern=r"^jsonl$")
    preparation_interface: str = Field(
        "zevo_remote_data_v1", pattern=r"^zevo_remote_data_v1$",
    )


class RemoteTrainingPackage(BaseModel):
    """Engine-owned package carried to the training host (never raw rows)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(1, ge=1, le=1)
    source: RemoteSource
    training_method: str = Field(min_length=1)
    method_format: str = Field(min_length=1)
    preparation_interface: str = Field(
        "zevo_remote_data_v1", pattern=r"^zevo_remote_data_v1$",
    )
    data_intent_signature: str = Field(pattern=_SHA256_PATTERN)
    prepare_script_sha256: str = Field(pattern=_SHA256_PATTERN)
    data_recipe_sha256: str = Field(pattern=_SHA256_PATTERN)
    data_signature: str = Field(pattern=_SHA256_PATTERN)
    semantic_fingerprint_version: Literal[2, 3]
    recipe_hash_version: Literal[1, 2] = 1
    legacy_data_recipe_sha256: str = ""
    blocked_semantic_fingerprints: list[str] = Field(default_factory=list)
    overlap_policy: Literal["word8-min-coverage-95-v1"] | None = None
    blocked_scoring_shingles: list[list[str]] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_fingerprints(self) -> "RemoteTrainingPackage":
        if any(
            len(value) != 64
            or value.lower() != value
            or any(ch not in "0123456789abcdef" for ch in value)
            for value in self.blocked_semantic_fingerprints
        ):
            raise ValueError(
                "blocked_semantic_fingerprints must contain bare lowercase SHA-256 values"
            )
        if self.blocked_semantic_fingerprints != sorted(
            set(self.blocked_semantic_fingerprints)
        ):
            raise ValueError(
                "blocked_semantic_fingerprints must be sorted and unique"
            )
        if self.blocked_scoring_shingles and not self.overlap_policy:
            raise ValueError("scoring shingles require a versioned overlap policy")
        for group in self.blocked_scoring_shingles:
            if not group or group != sorted(set(group)) or any(
                not re.fullmatch(_SHA256_PATTERN, value) for value in group
            ):
                raise ValueError("scoring shingles must be sorted unique SHA-256 hashes")
        return self


class RemoteDatasetReceipt(BaseModel):
    """Small evidence file copied back after remote materialization."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(1, ge=1, le=1)
    data_signature: str = Field(pattern=_SHA256_PATTERN)
    dataset_path: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=_SHA256_PATTERN)
    profile_path: str = Field(min_length=1)
    n_rows_before_decontamination: int = Field(ge=1)
    n_rows: int = Field(ge=1)
    decontamination_removed_rows: int = Field(ge=0)
    record_fields: list[str] = Field(min_length=1)
    materialization_mode: Literal["rewrite", "hardlink", "reflink", "copy"] = (
        "rewrite"
    )

    @model_validator(mode="after")
    def validate_counts(self) -> "RemoteDatasetReceipt":
        if (
            self.n_rows_before_decontamination - self.decontamination_removed_rows
            != self.n_rows
        ):
            raise ValueError("remote dataset receipt row counts do not reconcile")
        if len(self.record_fields) != len(set(self.record_fields)):
            raise ValueError("remote dataset receipt fields must be unique")
        return self


class RemotePreparationReceipt(BaseModel):
    """Durable proof that expensive source preparation completed remotely."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(1, ge=1, le=1)
    data_intent_signature: str = Field(pattern=_SHA256_PATTERN)
    source: RemoteSource
    prepare_script_sha256: str = Field(pattern=_SHA256_PATTERN)
    recipe_hash_version: Literal[1, 2] = 1
    data_recipe_sha256: str = Field(pattern=_SHA256_PATTERN)
    preparation_signature: str = Field(pattern=_SHA256_PATTERN)
    dataset_path: str = Field(min_length=1)
    dataset_sha256: str = Field(pattern=_SHA256_PATTERN)
    profile_path: str = Field(min_length=1)
    profile_sha256: str = Field(pattern=_SHA256_PATTERN)
    n_rows: int = Field(ge=1)
    record_fields: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_fields(self) -> "RemotePreparationReceipt":
        if len(self.record_fields) != len(set(self.record_fields)):
            raise ValueError("remote preparation receipt fields must be unique")
        return self


def load_remote_dataset_spec(path: str | Path) -> RemoteDatasetSpec:
    try:
        return RemoteDatasetSpec.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid remote dataset spec {path}: {exc}") from exc


def load_remote_training_package(path: str | Path) -> RemoteTrainingPackage:
    try:
        return RemoteTrainingPackage.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid remote training package {path}: {exc}") from exc


def load_remote_dataset_receipt(path: str | Path) -> RemoteDatasetReceipt:
    try:
        return RemoteDatasetReceipt.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid remote dataset receipt {path}: {exc}") from exc


def load_remote_preparation_receipt(path: str | Path) -> RemotePreparationReceipt:
    try:
        return RemotePreparationReceipt.model_validate_json(
            Path(path).read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid remote preparation receipt {path}: {exc}") from exc


def remote_preparation_signature(
    *,
    data_intent_signature: str,
    source: RemoteSource,
    prepare_script_sha256: str,
    data_recipe_sha256: str,
) -> str:
    return hashlib.sha256(_canonical_json({
        "data_intent_signature": data_intent_signature,
        "source": source.model_dump(mode="json"),
        "prepare_script_sha256": prepare_script_sha256,
        "data_recipe_sha256": data_recipe_sha256,
    })).hexdigest()


def executable_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in recipe.items()
            if key not in {"direction", "audit_steps", "dataset_name"}
            and not (key == "constraints" and not value)}


def recipe_sha256(recipe: dict[str, Any], *, version: int = 2) -> str:
    if version not in {1, 2}:
        raise ValueError("unsupported recipe hash version")
    return hashlib.sha256(_canonical_json(executable_recipe(recipe) if version == 2 else recipe)).hexdigest()


def remote_data_signature(
    *,
    spec: RemoteDatasetSpec,
    recipe: dict[str, Any],
    prepare_script_sha256: str,
    blocked_semantic_fingerprints: Iterable[str] = (),
    semantic_fingerprint_version: int = 3,
    blocked_scoring_shingles: list[list[str]] | None = None,
) -> str:
    """Identity of immutable source + executable recipe + scoring exclusion.

    Remote bytes do not exist on the scheduler.  The receipt later binds this
    intent identity to the actual remote file SHA-256 and row count.
    """
    realized_recipe = executable_recipe(recipe)
    value = {
        "semantic_fingerprint_version": semantic_fingerprint_version,
        "remote_dataset_spec": spec.model_dump(mode="json"),
        "data_recipe": realized_recipe,
        "prepare_script_sha256": prepare_script_sha256,
        "blocked_semantic_fingerprints": sorted(set(blocked_semantic_fingerprints)),
    }
    if blocked_scoring_shingles is not None:
        value.update(overlap_policy=OVERLAP_POLICY, blocked_scoring_shingles=blocked_scoring_shingles)
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def remote_source_fingerprint(spec: RemoteDatasetSpec) -> str:
    """Canonical immutable identity copied into DataRecipe.source_fingerprint."""
    if isinstance(spec.source, RemotePreparedSource) and spec.source.kind == "file":
        return spec.source.source_sha256
    return hashlib.sha256(_canonical_json(spec.source.model_dump(mode="json"))).hexdigest()


def build_remote_training_package(
    *,
    spec: RemoteDatasetSpec,
    recipe: dict[str, Any],
    prepare_script_path: str | Path,
    blocked_semantic_fingerprints: Iterable[str],
    data_intent_signature: str,
    recipe_path: str | Path | None = None,
    semantic_fingerprint_version: int = 3,
    blocked_scoring_shingles: list[list[str]] | None = None,
) -> RemoteTrainingPackage:
    script_hash = file_sha256(prepare_script_path)
    recipe_for_hash = recipe
    if recipe_path is not None:
        try:
            loaded_recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid remote data recipe {recipe_path}: {exc}") from exc
        if not isinstance(loaded_recipe, dict):
            raise ValueError("remote data recipe must be a JSON object")
        recipe_for_hash = loaded_recipe
    recipe_hash = recipe_sha256(recipe_for_hash)
    blocked = sorted(set(blocked_semantic_fingerprints))
    if blocked_scoring_shingles is not None:
        blocked_scoring_shingles = [list(g) for g in sorted({tuple(sorted(set(g))) for g in blocked_scoring_shingles if g})]
    signature = remote_data_signature(
        spec=spec,
        recipe=recipe,
        prepare_script_sha256=script_hash,
        blocked_semantic_fingerprints=blocked,
        blocked_scoring_shingles=blocked_scoring_shingles,
        semantic_fingerprint_version=semantic_fingerprint_version,
    )
    return RemoteTrainingPackage(
        semantic_fingerprint_version=semantic_fingerprint_version,
        recipe_hash_version=2,
        legacy_data_recipe_sha256=recipe_sha256(recipe_for_hash, version=1),
        source=spec.source,
        training_method=spec.training_method,
        method_format=spec.method_format,
        data_intent_signature=data_intent_signature,
        prepare_script_sha256=script_hash,
        data_recipe_sha256=recipe_hash,
        data_signature=signature,
        blocked_semantic_fingerprints=blocked,
        overlap_policy=OVERLAP_POLICY if blocked_scoring_shingles is not None else None,
        blocked_scoring_shingles=blocked_scoring_shingles or [],
    )


_SEMANTIC_METADATA_KEYS = {
    "id", "row_id", "example_id", "index", "source", "split", "category",
    "num_turns", "role",
}

_QUESTION_FIELD_KEYS = {
    "question", "question_content", "prompt", "problem", "query", "input",
    "instruction", "context", "passage", "text", "choices", "options",
}

_ANSWER_FIELD_KEYS = {
    "answer", "answers", "response", "responses", "output", "completion",
    "target", "label", "labels", "solution", "rationale", "reference",
    "reference_answer", "expected", "gold", "ground_truth",
}


def _semantic_value(value: Any, *, version: int = 3) -> Any:
    """Canonical, typed input content; mapping order is never evidence.

    Version 2 retains its frozen whitespace/case normalization; version 3
    preserves exact text and all nested keys. Explicit type tags prevent
    numeric/boolean/null values and nested boundaries from
    disappearing or colliding with text and delimiter-joined sequences.
    """
    if isinstance(value, dict):
        return ["object", [
            [str(key), _semantic_value(child, version=version)]
            for key, child in sorted(value.items(), key=lambda item: str(item[0]))
            if version != 2 or str(key).casefold() not in _SEMANTIC_METADATA_KEYS
        ]]
    if isinstance(value, (list, tuple)):
        return ["array", [_semantic_value(child, version=version) for child in value]]
    if value is None:
        return ["null"]
    if isinstance(value, bool):
        return ["bool", value]
    if isinstance(value, (int, float)):
        return ["number", value]
    if isinstance(value, str):
        return ["text", " ".join(value.split()).casefold() if version == 2 else value]
    raise ValueError(f"unsupported semantic input type: {type(value).__name__}")


def _semantic_fingerprint(record: dict[str, Any], *, version: int = 3) -> str:
    """Fingerprint model inputs with canonical order and typed boundaries.

    A single question, one user message, and one keyed instruction share the
    same input-turn representation; supervised assistant targets stay absent.
    Multi-field and structured inputs preserve their keys and list ordering.
    """
    if version not in {2, 3}:
        raise ValueError("unsupported semantic fingerprint version")
    messages = record.get("messages")
    if isinstance(messages, list):
        inputs = [message.get("content") for message in messages
                  if isinstance(message, dict)
                  and str(message.get("role") or "").strip().casefold() in {"user", "human"}]
        if version == 3:
            # Keep conditioning roles/content and prior assistant context. Only
            # the final assistant target is excluded from the model's input.
            turns = [dict(m) for m in messages if isinstance(m, dict)]
            if turns and str(turns[-1].get("role", "")).casefold() in {"assistant", "gpt"}:
                turns.pop()
            if len(turns) == 1 and str(turns[0].get("role", "")).casefold() in {"user", "human"}:
                inputs = [turns[0].get("content")]
            else:
                inputs = [{"messages": turns}]
    elif isinstance(record.get("instruction"), dict):
        instructions = record["instruction"]
        def turn_key(key: Any) -> tuple[int, Any]:
            text = str(key)
            return (0, int(text)) if text.isdecimal() else (1, text)
        inputs = [instructions[key] for key in sorted(instructions, key=turn_key)]
    else:
        question_keys = _QUESTION_FIELD_KEYS | ({"system", "system_prompt", "tools", "functions", "history", "environment"}
                                               if version == 3 else set())
        selected = {key: value for key, value in record.items()
                    if key.casefold() in question_keys}
        if not selected:
            selected = {key: value for key, value in record.items()
                        if key.casefold() not in _ANSWER_FIELD_KEYS | _SEMANTIC_METADATA_KEYS}
        if not selected:
            return ""
        # Preserve the common cross-schema single-question equivalence.
        inputs = ([next(iter(selected.values()))]
                  if len(selected) == 1 and next(iter(selected)).casefold() in _QUESTION_FIELD_KEYS
                  else [selected])
    if not inputs:
        return ""
    encoded = json.dumps([f"semantic-v{version}", [_semantic_value(item, version=version) for item in inputs]],
                         ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()



# Frozen decontamination policy: audit-compatible 8-word coverage >= 95%.
# Hashes, never scoring text/answers, cross the engine/remote boundary.
OVERLAP_POLICY = "word8-min-coverage-95-v1"

def _overlap_texts(row):
    def parsed(v):
        if isinstance(v, str) and v.lstrip().startswith(('[', '{')):
            try:
                return json.loads(v)
            except ValueError:
                pass
        return v
    for key in ('messages', 'conversations'):
        ms = parsed(row.get(key))
        if isinstance(ms, list):
            result = [m.get('content', m.get('value', '')) for m in ms
                      if isinstance(m, dict) and m.get('role', m.get('from')) in ('user', 'human')]
            return [x for x in result if isinstance(x, str) and x.strip()]
    instruction = parsed(row.get('instruction'))
    if isinstance(instruction, dict):
        return [v for v in instruction.values() if isinstance(v, str) and v.strip()]
    for key in ('question', 'question_content', 'problem', 'prompt', 'query'):
        value = parsed(row.get(key))
        if isinstance(value, str) and value.strip():
            # Keep the underlying question independently of options/prompt wrappers.
            return [value]
        if isinstance(value, list):
            return [m['content'] for m in value if isinstance(m, dict)
                    and m.get('role') == 'user' and isinstance(m.get('content'), str)]
    inp = row.get('input')
    if isinstance(inp, str) and inp.strip():
        return [inp, (instruction + '\n' + inp)] if isinstance(instruction, str) and instruction.strip() else [inp]
    if isinstance(instruction, str) and instruction.strip():
        return [instruction]
    for key in ('text', 'context', 'passage'):
        if isinstance(row.get(key), str) and row[key].strip():
            return [row[key]]
    return []


def scoring_shingles(record: dict[str, Any]) -> list[list[str]]:
    variants = []
    for text in _overlap_texts(record):
        words = re.findall(r"\w+", " ".join(unicodedata.normalize("NFKC", text).casefold().split()))
        shingles = {hashlib.sha256(" ".join(words[i:i+8]).encode()).hexdigest()
                    for i in range(len(words)-7)}
        if shingles:
            variants.append(sorted(shingles))
    return variants


class ScoringOverlapMatcher:
    """Lossless rare-anchor retrieval, including both containment directions."""

    def __init__(self, references: Iterable[Iterable[str]] = ()):
        self.references = [frozenset(r) for r in references if r]
        self.inverted = collections.defaultdict(list)
        self.anchors = collections.defaultdict(list)
        for i, grams in enumerate(self.references):
            for g in grams:
                self.inverted[g].append(i)
        for i, grams in enumerate(self.references):
            k = len(grams) - (95 * len(grams) + 99) // 100 + 1
            for g in sorted(grams, key=lambda g: len(self.inverted[g]))[:k]:
                self.anchors[g].append(i)

    def matches(self, record: dict[str, Any]) -> bool:
        if not self.references:
            return False
        for variant in scoring_shingles(record):
            grams = set(variant)
            candidates = {i for g in grams for i in self.anchors.get(g, ())
                          if len(self.references[i]) <= len(grams)}
            k = len(grams) - (95 * len(grams) + 99) // 100 + 1
            for g in sorted(grams, key=lambda g: len(self.inverted.get(g, ())))[:k]:
                candidates.update(i for i in self.inverted.get(g, ())
                                  if len(self.references[i]) > len(grams))
            if any(len(grams & self.references[i]) * 100 >= 95 * min(len(grams), len(self.references[i]))
                   for i in candidates):
                return True
        return False


def _scan_jsonl(
    path: Path, *, blocked: set[str] | None = None, semantic_fingerprint_version: int = 3,
    overlap: ScoringOverlapMatcher | None = None,
) -> tuple[int, list[str], int, str]:
    """Validate a JSONL artifact without retaining a multi-GB dataset in RAM."""
    n_rows = 0
    removed = 0
    fields: list[str] = []
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            digest.update(raw_line)
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid JSONL at line {line_number}: {exc}") from exc
            if not isinstance(row, dict) or not row:
                raise ValueError(
                    f"remote prepared row {line_number} must be a non-empty object"
                )
            for key in row:
                if key not in fields:
                    fields.append(key)
            n_rows += 1
            if (blocked and _semantic_fingerprint(row, version=semantic_fingerprint_version) in blocked) or (overlap and overlap.matches(row)):
                removed += 1
    if not n_rows:
        raise ValueError("remote preparation produced zero training rows")
    return n_rows, fields, removed, digest.hexdigest()


def _filter_jsonl_atomic(
    source: Path, destination: Path, *, blocked: set[str], semantic_fingerprint_version: int = 3,
    overlap: ScoringOverlapMatcher | None = None,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            with source.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid JSONL at line {line_number}: {exc}"
                        ) from exc
                    if _semantic_fingerprint(row, version=semantic_fingerprint_version) in blocked or (overlap and overlap.matches(row)):
                        continue
                    output.write(json.dumps(
                        row, ensure_ascii=False, separators=(",", ":"),
                    ))
                    output.write("\n")
        os.replace(temporary, destination)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def _link_reflink_or_copy_atomic(source: Path, destination: Path) -> str:
    """Publish immutable bytes cheaply while retaining an independent path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent),
    )
    os.close(fd)
    os.unlink(temporary)
    try:
        try:
            os.link(source, temporary)
            mode = "hardlink"
        except OSError:
            try:
                subprocess.run(
                    ["cp", "--reflink=always", "--", str(source), temporary],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                mode = "reflink"
            except (OSError, subprocess.CalledProcessError):
                shutil.copy2(source, temporary)
                mode = "copy"
        os.replace(temporary, destination)
        return mode
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def record_remote_preparation(
    *,
    data_intent_signature: str,
    spec_path: str | Path,
    recipe_path: str | Path,
    prepare_script_path: str | Path,
    dataset_path: str | Path,
    profile_path: str | Path,
    receipt_path: str | Path,
) -> RemotePreparationReceipt:
    """Persist exact reusable evidence immediately after expensive preparation."""
    spec = load_remote_dataset_spec(spec_path)
    if isinstance(spec.source, RemotePreparedSource) and spec.source.kind == "file":
        if file_sha256(spec.source.remote_path) != spec.source.source_sha256:
            raise ValueError("uploaded remote source differs from its pinned SHA-256")
    try:
        recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid remote data recipe {recipe_path}: {exc}") from exc
    if not isinstance(recipe, dict):
        raise ValueError("remote data recipe must be a JSON object")
    dataset = Path(dataset_path).resolve()
    profile = Path(profile_path).resolve()
    if not profile.is_file() or profile.stat().st_size == 0:
        raise ValueError("remote preparation profile is missing or empty")
    n_rows, fields, _removed, dataset_hash = _scan_jsonl(dataset)
    script_hash = file_sha256(prepare_script_path)
    recipe_hash = recipe_sha256(recipe)
    receipt = RemotePreparationReceipt(
        recipe_hash_version=2,
        data_intent_signature=data_intent_signature,
        source=spec.source,
        prepare_script_sha256=script_hash,
        data_recipe_sha256=recipe_hash,
        preparation_signature=remote_preparation_signature(
            data_intent_signature=data_intent_signature,
            source=spec.source,
            prepare_script_sha256=script_hash,
            data_recipe_sha256=recipe_hash,
        ),
        dataset_path=str(dataset),
        dataset_sha256=dataset_hash,
        profile_path=str(profile),
        profile_sha256=file_sha256(profile),
        n_rows=n_rows,
        record_fields=fields,
    )
    _write_json_atomic(Path(receipt_path).resolve(), receipt.model_dump(mode="json"))
    return receipt


def validate_remote_preparation(
    *,
    receipt_path: str | Path,
    data_intent_signature: str,
    spec_path: str | Path,
    recipe_path: str | Path,
    prepare_script_path: str | Path,
    dataset_path: str | Path,
    profile_path: str | Path,
) -> RemotePreparationReceipt:
    """Accept a cached preparation only when identity, schema and bytes match."""
    receipt = load_remote_preparation_receipt(receipt_path)
    spec = load_remote_dataset_spec(spec_path)
    try:
        recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid remote data recipe {recipe_path}: {exc}") from exc
    if not isinstance(recipe, dict):
        raise ValueError("remote data recipe must be a JSON object")
    dataset = Path(dataset_path).resolve()
    profile = Path(profile_path).resolve()
    script_hash = file_sha256(prepare_script_path)
    recipe_hash = recipe_sha256(recipe, version=receipt.recipe_hash_version)
    expected_signature = remote_preparation_signature(
        data_intent_signature=data_intent_signature,
        source=spec.source,
        prepare_script_sha256=script_hash,
        data_recipe_sha256=recipe_hash,
    )
    n_rows, fields, _removed, dataset_hash = _scan_jsonl(dataset)
    expected = {
        "data_intent_signature": data_intent_signature,
        "source": spec.source,
        "prepare_script_sha256": script_hash,
        "data_recipe_sha256": recipe_hash,
        "preparation_signature": expected_signature,
        "dataset_path": str(dataset),
        "dataset_sha256": dataset_hash,
        "profile_path": str(profile),
        "profile_sha256": file_sha256(profile),
        "n_rows": n_rows,
        "record_fields": fields,
    }
    mismatched = [
        name for name, value in expected.items()
        if getattr(receipt, name) != value
    ]
    if mismatched:
        raise ValueError(
            "remote preparation receipt does not match current artifacts: "
            + ", ".join(mismatched)
        )
    return receipt


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def materialize_remote_training_data(
    *,
    package_path: str | Path,
    prepare_script_path: str | Path,
    output_path: str | Path,
    cache_dir: str | Path,
    receipt_path: str | Path,
) -> RemoteDatasetReceipt:
    package = load_remote_training_package(package_path)
    prepare_script = Path(prepare_script_path).resolve()
    if file_sha256(prepare_script) != package.prepare_script_sha256:
        raise ValueError("remote prepare script differs from the engine-bound SHA-256")

    output = Path(output_path).resolve()
    receipt_file = Path(receipt_path).resolve()
    profile = output.with_name("data_profile.json")
    if output.is_file() and receipt_file.is_file():
        previous = load_remote_dataset_receipt(receipt_file)
        if (
            previous.data_signature == package.data_signature
            and previous.dataset_path == str(output)
            and previous.dataset_sha256 == file_sha256(output)
        ):
            return previous

    output.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    raw = output.with_name(f".{output.name}.before-decontamination.jsonl")
    command = [sys.executable, str(prepare_script), "--cache-dir", str(cache),
               "--output", str(raw), "--profile", str(profile)]
    if isinstance(package.source, RemoteHuggingFaceSource):
        command.extend(["--dataset-id", package.source.dataset_id,
                        "--dataset-split", package.source.split,
                        "--dataset-revision", package.source.revision])
        if package.source.config:
            command.extend(["--dataset-config", package.source.config])
    else:
        if package.source.kind == "file" and file_sha256(package.source.remote_path) != package.source.source_sha256:
            raise ValueError("uploaded remote source differs from its pinned SHA-256")
        command.extend(["--source-json", package.source.model_dump_json()])
    environment = dict(os.environ)
    environment.setdefault("HF_HOME", str(cache))
    subprocess.run(command, check=True, env=environment)
    try:
        return finalize_remote_training_data(
            package_path=package_path,
            prepared_path=raw,
            output_path=output,
            receipt_path=receipt_file,
            profile_path=profile,
        )
    finally:
        try:
            raw.unlink()
        except OSError:
            pass


def finalize_remote_training_data(
    *,
    package_path: str | Path,
    prepared_path: str | Path,
    output_path: str | Path,
    receipt_path: str | Path,
    profile_path: str | Path = "",
    preparation_receipt_path: str | Path = "",
) -> RemoteDatasetReceipt:
    """Finalize an existing remote dataset without exposing scoring hashes to Data."""
    package = load_remote_training_package(package_path)
    prepared = Path(prepared_path).resolve()
    output = Path(output_path).resolve()
    receipt_file = Path(receipt_path).resolve()
    profile = (
        Path(profile_path).resolve()
        if str(profile_path)
        else output.with_name("data_profile.json")
    )
    if output.is_file() and receipt_file.is_file():
        previous = load_remote_dataset_receipt(receipt_file)
        if (
            previous.data_signature == package.data_signature
            and previous.dataset_path == str(output)
            and previous.dataset_sha256 == file_sha256(output)
        ):
            return previous

    blocked = set(package.blocked_semantic_fingerprints)
    overlap = ScoringOverlapMatcher(package.blocked_scoring_shingles)
    n_rows_before, fields, removed, prepared_hash = _scan_jsonl(
        prepared, blocked=blocked, semantic_fingerprint_version=package.semantic_fingerprint_version, overlap=overlap,
    )
    n_rows = n_rows_before - removed
    if not n_rows:
        raise ValueError(
            "all remotely prepared Training rows duplicate a hidden scoring population"
        )
    if not profile.is_file():
        _write_json_atomic(profile, {
            "schema_version": 1,
            "n_rows_before_decontamination": n_rows_before,
            "record_fields": fields,
        })

    if preparation_receipt_path:
        preparation_receipt = Path(preparation_receipt_path).resolve()
        expected_preparation = RemotePreparationReceipt(
            recipe_hash_version=package.recipe_hash_version,
            data_intent_signature=package.data_intent_signature,
            source=package.source,
            prepare_script_sha256=package.prepare_script_sha256,
            data_recipe_sha256=package.data_recipe_sha256,
            preparation_signature=remote_preparation_signature(
                data_intent_signature=package.data_intent_signature,
                source=package.source,
                prepare_script_sha256=package.prepare_script_sha256,
                data_recipe_sha256=package.data_recipe_sha256,
            ),
            dataset_path=str(prepared),
            dataset_sha256=prepared_hash,
            profile_path=str(profile),
            profile_sha256=file_sha256(profile),
            n_rows=n_rows_before,
            record_fields=fields,
        )
        if preparation_receipt.is_file():
            existing_preparation = load_remote_preparation_receipt(
                preparation_receipt
            )
            if existing_preparation.recipe_hash_version == 1 and package.recipe_hash_version == 2:
                # Old receipts have no executable-only hash. Accept them only
                # against the full current recipe digest, never guessed metadata.
                legacy_hash = package.legacy_data_recipe_sha256
                expected_preparation = expected_preparation.model_copy(update={
                    "recipe_hash_version": 1, "data_recipe_sha256": legacy_hash,
                    "preparation_signature": remote_preparation_signature(
                        data_intent_signature=package.data_intent_signature,
                        source=package.source, prepare_script_sha256=package.prepare_script_sha256,
                        data_recipe_sha256=legacy_hash),
                })
            if existing_preparation != expected_preparation:
                raise ValueError(
                    "remote preparation receipt is partial, stale, or semantically different"
                )
        else:
            _write_json_atomic(
                preparation_receipt,
                expected_preparation.model_dump(mode="json"),
            )

    materialization_mode: Literal["rewrite", "hardlink", "reflink", "copy"]
    if removed:
        _filter_jsonl_atomic(prepared, output, blocked=blocked, semantic_fingerprint_version=package.semantic_fingerprint_version, overlap=overlap)
        materialization_mode = "rewrite"
        output_hash = file_sha256(output)
    else:
        materialization_mode = _link_reflink_or_copy_atomic(prepared, output)
        output_hash = prepared_hash
    receipt = RemoteDatasetReceipt(
        data_signature=package.data_signature,
        dataset_path=str(output),
        dataset_sha256=output_hash,
        profile_path=str(profile),
        n_rows_before_decontamination=n_rows_before,
        n_rows=n_rows,
        decontamination_removed_rows=removed,
        record_fields=fields,
        materialization_mode=materialization_mode,
    )
    _write_json_atomic(receipt_file, receipt.model_dump(mode="json"))
    return receipt


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zevo remote training-data helper")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-spec")
    validate.add_argument("spec_path")
    validate.add_argument("--dataset-id", default="")
    validate.add_argument("--dataset-split", default="train")
    validate.add_argument("--dataset-config", default="")
    validate.add_argument("--training-method", required=True)
    validate.add_argument("--source-identity", default="")
    validate.add_argument("--source-fingerprint", default="")

    materialize = subparsers.add_parser("materialize")
    materialize.add_argument("--package", required=True)
    materialize.add_argument("--prepare-script", required=True)
    materialize.add_argument("--output", required=True)
    materialize.add_argument("--cache-dir", required=True)
    materialize.add_argument("--receipt", required=True)

    finalize = subparsers.add_parser("finalize")
    finalize.add_argument("--package", required=True)
    finalize.add_argument("--prepared", required=True)
    finalize.add_argument("--output", required=True)
    finalize.add_argument("--receipt", required=True)
    finalize.add_argument("--profile", default="")
    finalize.add_argument("--preparation-receipt", default="")

    record_prepared = subparsers.add_parser("record-prepared")
    record_prepared.add_argument("--data-intent-signature", required=True)
    record_prepared.add_argument("--spec", required=True)
    record_prepared.add_argument("--recipe", required=True)
    record_prepared.add_argument("--prepare-script", required=True)
    record_prepared.add_argument("--dataset", required=True)
    record_prepared.add_argument("--profile", required=True)
    record_prepared.add_argument("--receipt", required=True)

    check_prepared = subparsers.add_parser("check-prepared")
    check_prepared.add_argument("--data-intent-signature", required=True)
    check_prepared.add_argument("--spec", required=True)
    check_prepared.add_argument("--recipe", required=True)
    check_prepared.add_argument("--prepare-script", required=True)
    check_prepared.add_argument("--dataset", required=True)
    check_prepared.add_argument("--profile", required=True)
    check_prepared.add_argument("--receipt", required=True)

    args = parser.parse_args(argv)
    if args.command == "validate-spec":
        spec = load_remote_dataset_spec(args.spec_path)
        validate_source_selection(spec, dataset_id=args.dataset_id,
                                  dataset_split=args.dataset_split, dataset_config=args.dataset_config,
                                  source_identity=args.source_identity,
                                  source_fingerprint=args.source_fingerprint)
        if spec.training_method != args.training_method:
            raise ValueError("remote dataset spec training method differs from the work order")
        print(json.dumps({
            "spec": spec.model_dump(mode="json"),
            "source_fingerprint": remote_source_fingerprint(spec),
        }, sort_keys=True))
        return 0
    if args.command in {"record-prepared", "check-prepared"}:
        operation = (
            record_remote_preparation
            if args.command == "record-prepared"
            else validate_remote_preparation
        )
        receipt = operation(
            data_intent_signature=args.data_intent_signature,
            spec_path=args.spec,
            recipe_path=args.recipe,
            prepare_script_path=args.prepare_script,
            dataset_path=args.dataset,
            profile_path=args.profile,
            receipt_path=args.receipt,
        )
        print(receipt.model_dump_json())
        return 0

    if args.command == "materialize":
        receipt = materialize_remote_training_data(
            package_path=args.package,
            prepare_script_path=args.prepare_script,
            output_path=args.output,
            cache_dir=args.cache_dir,
            receipt_path=args.receipt,
        )
    else:
        receipt = finalize_remote_training_data(
            package_path=args.package,
            prepared_path=args.prepared,
            output_path=args.output,
            receipt_path=args.receipt,
            profile_path=args.profile,
            preparation_receipt_path=args.preparation_receipt,
        )
    print(receipt.model_dump_json())
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised on the remote host
    raise SystemExit(_main())
