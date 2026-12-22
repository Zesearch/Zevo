import asyncio
import json
import sys
from uuid import uuid4

import pytest

from zevo.engine.dataset_cache_worker import prepare_cache
from zevo.engine.remote_datasets import MaterializeError, _cache_identity, _store_materialization
from zevo.engine.run import setup_progress
from zevo import large_fields


def cache(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("question,answer\nhello,world\n")
    _, identity = _cache_identity(hub_id="test/data", split="test", config="default", limit=0, token="")
    entry = tmp_path / "cache"
    _store_materialization(entry=entry, identity=identity, source=source,
                           columns=["question", "answer"], n_rows=1, config="default", split="test")
    return dict(entry=entry, identity=identity, out_dir=str(tmp_path / "out"), scope="test")


def test_same_scope_does_not_parse_or_rewrite_csv(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    text = "question,answer\nx," + "a" * (2 * 1024 * 1024) + "\n"
    path.write_text(text)
    before = path.stat().st_mtime_ns
    def forbidden(*args):
        raise AssertionError("same-scope cache must not parse CSV")
    monkeypatch.setattr(large_fields.csv, "reader", forbidden)
    progress = []
    large_fields.rehome_csv(path, scope="test", progress=lambda message, **kw: progress.append(kw))
    assert path.read_text() == text and path.stat().st_mtime_ns == before
    assert progress[-1]["processed"] == progress[-1]["total"] == path.stat().st_size


@pytest.mark.asyncio
async def test_cache_worker_progress_survives_polling_and_resets_with_next_dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("ZEVO_RUN_SETUP_DIR", str(tmp_path / "progress"))
    ident = str(uuid4())
    token = setup_progress.bind(ident)
    try:
        setup_progress.update(phase="benchmarks", completed=0, total=3, label="Example")
        result = await prepare_cache(**cache(tmp_path))
        state = setup_progress.read(ident)
        assert result[2] == 1
        assert state["detail"] == "Cached data ready"
        assert state["processed_rows"] == 1
        assert (state["completed"], state["total"], state["label"]) == (0, 3, "Example")
        from zevo.api.routers.shared.runs import get_run_setup_progress
        from uuid import UUID
        response = await get_run_setup_progress(UUID(ident))
        assert response.detail == "Cached data ready" and response.processed_rows == 1
        setup_progress.update(phase="benchmarks", completed=1, total=3, label="Next")
        assert "detail" not in setup_progress.read(ident)
    finally:
        setup_progress.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["killed", "timeout", "cancelled"])
async def test_child_failure_isolated_and_partial_files_removed(tmp_path, monkeypatch, kind):
    kwargs = cache(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    partial = out / ".validation.csv.rehome"
    partial.write_text("partial")
    original = (kwargs["entry"] / "dataset.csv").read_bytes()
    spawn = asyncio.create_subprocess_exec
    children = []
    async def replacement(*args, **options):
        code = "import os,signal,sys,time; sys.stdin.read(); "
        code += "os.kill(os.getpid(),signal.SIGKILL)" if kind == "killed" else "time.sleep(60)"
        child = await spawn(sys.executable, "-c", code, **options)
        children.append(child)
        return child
    monkeypatch.setattr(asyncio, "create_subprocess_exec", replacement)
    if kind == "timeout":
        monkeypatch.setenv("ZEVO_DATASET_CONVERSION_TIMEOUT_SECONDS", "0.1")
    task = asyncio.create_task(prepare_cache(**kwargs))
    if kind == "cancelled":
        while not children:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(MaterializeError, match="SIGKILL" if kind == "killed" else "timed out"):
            await task
    assert children[0].returncode is not None
    assert not partial.exists()
    assert (kwargs["entry"] / "dataset.csv").read_bytes() == original
