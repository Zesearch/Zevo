from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from zevo.engine.run import measurement_storage as storage
from zevo.engine.run import remeasurement as rm


def legacy_run():
    payload = {"prompt": "Long original prompt " * 4000}
    evidence = {"outputs": ["complete previous output " * 1000], "truncated": 3}
    return SimpleNamespace(id="run", tenant_id="tenant", lifecycle={"unrelated": {"keep": True},
        storage.KEY: [{"id": str(i), "status": "published", "lane": "held_out_test",
            "base_model": "base", "configs": {"benchmark": "/frozen.yaml"},
            "cohort": [{"source_id": "source", "inference_id": "infer", "evaluation_id": "eval",
                "request_payload": deepcopy(payload), "request_inputs": {"dataset": "original.csv"},
                "originals": {"benchmark": {"evidence": deepcopy(evidence)}},
                "retained": {"benchmark": {"reason": "unchanged_configuration", "evidence": deepcopy(evidence)}},
                "inference_attempt": {"revision": str(i), "started_at": "2026-12-17T10:00:00Z",
                    "active_members": ["benchmark"], "previous_payload": deepcopy(payload)}}]}
        for i in range(5)]})


def test_migration_preserves_full_history_and_deduplicates_snapshots(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEVO_WORK_DIR", str(tmp_path / "runs"))
    run = legacy_run()
    before = deepcopy(run.lifecycle)
    assert storage.compact_history(run)
    assert len(json.dumps(run.lifecycle)) < len(json.dumps(before)) / 30
    assert [deepcopy(b) for b in rm.batches(run)] == before[storage.KEY]
    assert run.lifecycle["unrelated"] == before["unrelated"]
    refs = []
    for index in run.lifecycle[storage.KEY]:
        document = storage._read(index[storage.REFERENCE])
        refs.append(document["cohort"][0]["request_payload"])
        assert document["cohort"][0]["request_payload"] == document["cohort"][0]["inference_attempt"]["previous_payload"]
    assert all(ref == refs[0] for ref in refs)
    assert not storage.compact_history(run)
    assert rm.replay_ids(rm.batches(run)[0]) == {"infer", "eval"}
    assert rm.progress_attempts(run, "infer")[0]["revision"] == "0"


def test_only_updated_revision_changes_and_old_reference_remains_readable(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEVO_WORK_DIR", str(tmp_path / "runs"))
    run = legacy_run()
    storage.compact_history(run)
    indices = deepcopy(run.lifecycle[storage.KEY])
    changed = deepcopy(rm.batches(run)[-1])
    changed["status"] = "running"
    changed["cohort"][0]["request_payload"]["prompt"] = "revised"
    rm._store(run, changed)
    assert run.lifecycle[storage.KEY][:-1] == indices[:-1]
    assert deepcopy(rm.pending(run)) == changed
    assert deepcopy(storage.StoredBatch(indices[-1]))["status"] == "published"


def test_status_and_replay_identity_do_not_read_artifact_files(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEVO_WORK_DIR", str(tmp_path / "runs"))
    run = legacy_run()
    storage.compact_history(run)
    def forbidden(*args):
        raise AssertionError("overview must not read history files")
    monkeypatch.setattr(storage, "_read", forbidden)
    assert rm.pending(run) is None
    assert rm.is_replay(run, SimpleNamespace(id="infer"))
    assert all(b["status"] == "published" for b in rm.batches(run))


def test_corrupt_file_fails_closed_and_failed_write_does_not_change_lifecycle(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEVO_WORK_DIR", str(tmp_path / "runs"))
    run = legacy_run()
    before = deepcopy(run.lifecycle)
    def fail(*args):
        raise OSError("shared storage unavailable")
    with monkeypatch.context() as patch:
        patch.setattr(storage.os, "replace", fail)
        with pytest.raises(OSError):
            storage.compact_history(run)
    assert run.lifecycle == before
    storage.compact_history(run)
    index = run.lifecycle[storage.KEY][0]
    storage._path(index[storage.REFERENCE]).write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        deepcopy(rm.batches(run)[0])


def test_reference_cannot_escape_private_store():
    with pytest.raises(ValueError):
        storage._read("../../etc/passwd")
