"""Immutable measurement history outside the frequently updated Run JSON.

Files live on the same durable shared volume as artifacts, outside agent work
directories. Publish files before their database references; a rolled-back
transaction can leave harmless unreferenced files, never a partial document.
"""
from collections.abc import MutableMapping
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from zevo.paths import work_dir_root

REFERENCE = "measurement_document"
KEY = "token_budget_remeasurements"
_BLOB = "$zevo_measurement_blob_v1"
_SNAPSHOTS = {"request_payload", "request_inputs", "previous_payload", "previous_inputs",
              "originals", "retained", "assets", "evidence", "previous_trial"}


def _root(run):
    # Hash identifiers to avoid path traversal, including legacy/custom run IDs.
    identity = str(getattr(run, "tenant_id", "") or "") + "/" + run.id
    # The reference includes the namespace so projected Run objects need not
    # carry tenant metadata to resolve it. No caller supplies an absolute path.
    namespace = hashlib.sha256(identity.encode()).hexdigest()
    return namespace


def _path(reference):
    if not re.fullmatch(r"[a-f0-9]{64}/[a-f0-9]{64}", reference):
        raise ValueError("Invalid measurement document reference")
    namespace, digest = reference.split("/")
    return Path(work_dir_root()).parent / ".measurement-history" / namespace / (digest + ".json")


def _write(namespace, value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    reference = namespace + "/" + hashlib.sha256(data).hexdigest()
    path = _path(reference)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError("Measurement document checksum mismatch")
        return reference
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return reference


def _read(reference):
    data = _path(reference).read_bytes()
    if hashlib.sha256(data).hexdigest() != reference.split("/")[1]:
        raise ValueError("Measurement document checksum mismatch")
    return json.loads(data)


def _pack(namespace, value):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            packed = _pack(namespace, child)
            # Reuse identical requests/evidence across revisions. Small values
            # stay inline to avoid a file per scalar or tiny dictionary.
            if key in _SNAPSHOTS and len(json.dumps(packed)) >= 4096:
                packed = {_BLOB: _write(namespace, packed)}
            result[key] = packed
        return result
    if isinstance(value, list):
        return [_pack(namespace, child) for child in value]
    return value


def _unpack(value):
    if isinstance(value, dict):
        if set(value) == {_BLOB}:
            return _unpack(_read(value[_BLOB]))
        return {key: _unpack(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_unpack(child) for child in value]
    return value


def store_batch(run, batch):
    body = deepcopy(batch)
    reference = _write(_root(run), _pack(_root(run), body))
    # Keep the existing SQL projections and cheap status checks independent of
    # filesystem reads. Full snapshots and diagnostics are never in this index.
    index = {key: deepcopy(body[key]) for key in
             ("id", "status", "lane", "base_model", "reuse_tickets", "handoff_pending", "configs", "storage_version")
             if key in body}
    index["cohort"] = []
    for member in body.get("cohort", []):
        item = {key: deepcopy(member[key]) for key in
                ("source_id", "inference_id", "evaluation_id", "active_members") if key in member}
        for kind in ("inference_attempt", "evaluation_attempt"):
            if kind in member:
                item[kind] = {key: deepcopy(member[kind][key]) for key in
                              ("revision", "started_at", "active_members") if key in member[kind]}
        item["retained"] = {key: bool(value) for key, value in member.get("retained", {}).items()}
        index["cohort"].append(item)
    index[REFERENCE] = reference
    return index


class StoredBatch(MutableMapping):
    """Read cheap index fields eagerly; load full evidence only when needed."""
    def __init__(self, index):
        self.index = index
        self._body = None

    def _load(self):
        if self._body is None:
            self._body = _unpack(_read(self.index[REFERENCE]))
        return self._body

    def __getitem__(self, key):
        if self._body is not None:
            return self._body[key]
        if key in {"id", "status", "lane", "base_model", "reuse_tickets", "handoff_pending"}:
            return self.index[key]
        return self._load()[key]

    def __setitem__(self, key, value):
        self._load()[key] = value

    def __delitem__(self, key):
        del self._load()[key]

    def __iter__(self):
        return iter(self._load())

    def __len__(self):
        return len(self._load())

    def __deepcopy__(self, memo):
        return deepcopy(self._load(), memo)


def read_batches(run):
    return [StoredBatch(item) if REFERENCE in item else item
            for item in (getattr(run, "lifecycle", None) or {}).get(KEY, [])]


def compact_history(run):
    """Migrate legacy records; caller commits under its Run admission lock.

    Read back every migrated record before removing its inline representation.
    Re-running this migration is safe and preserves all revision identities.
    """
    existing = (run.lifecycle or {}).get(KEY, [])
    if not any(REFERENCE not in item for item in existing):
        return False
    compact = []
    for item in existing:
        if REFERENCE in item:
            compact.append(item)
            continue
        index = store_batch(run, item)
        if deepcopy(StoredBatch(index)) != item:
            raise ValueError("Measurement history migration did not round-trip")
        compact.append(index)
    run.lifecycle = {**run.lifecycle, KEY: compact}
    return True
