"""Bounded UI samples from verified remote training data, never training inputs."""
from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path
from typing import Any

from zevo.contracts.infrastructure import InfrastructureDeviceInfo
from zevo.engine.remote_training_data import (
    _write_json_atomic,
    load_remote_dataset_receipt,
)
from zevo.engine.run.remote_jobs import _ssh


# Executed on the assigned data host with only the Python standard library.
# Bound records, individual reads, and output before anything crosses SSH.
_REMOTE_READ = '''import json, sys
def clip(value, depth=0):
    if depth > 6:
        return "…"
    if isinstance(value, str):
        return value[:4000] + ("…" if len(value) > 4000 else "")
    if isinstance(value, list):
        return [clip(v, depth+1) for v in value[:30]]
    if isinstance(value, dict):
        return {str(k)[:200]: clip(v, depth+1) for k,v in list(value.items())[:30]}
    return value
rows = []
counts = {}
selected = sys.argv[2] if len(sys.argv) > 2 else ""
complete = False
try:
    with open(sys.argv[1], encoding="utf-8") as source:
        scanned = 0
        while (selected or len(rows) < 100) and scanned < (512 if selected else 8)*1024*1024:
            line = source.readline(256*1024+1)
            if not line:
                complete = True
                break
            scanned += len(line)
            if len(line) > 256*1024:
                raise ValueError("record too large")
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not a record")
            origin = row.get("source", row.get("dataset_source", row.get("dataset", "")))
            if isinstance(origin, dict):
                origin = origin.get("dataset", origin.get("dataset_name", origin.get("name", "")))
            origin = str(origin or "")
            counts[origin] = counts.get(origin, 0) + 1
            if selected and (origin != selected or len(rows) >= 100):
                continue
            row = clip(row)
            rendered = json.dumps(row, ensure_ascii=False)
            if len(rendered) > 16000:
                row = {"preview": rendered[:16000] + "…"}
            rows.append(row)
    print(json.dumps({"rows": rows, "source_counts": counts if complete else {}}, ensure_ascii=False))
except FileNotFoundError:
    print(json.dumps({"error": "missing"}))
except PermissionError:
    print(json.dumps({"error": "permission"}))
except (ValueError, UnicodeError, OSError, RecursionError):
    print(json.dumps({"error": "unreadable"}))
'''


async def remote_training_preview(
    *, info: InfrastructureDeviceInfo | None, dataset_path: str,
    receipt_path: str, source: str = "", source_counts: dict[str, int] | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Read the persisted sample first; backfill old artifacts on first view.

    The engine receipt binds both cache identity and the exact post-filter file.
    Failure is a preview failure only and never invalidates a Data result.
    """
    try:
        receipt = load_remote_dataset_receipt(receipt_path)
        if receipt.dataset_path != dataset_path:
            return [], "Preview unavailable: the verified dataset reference does not match."
    except (OSError, ValueError):
        return [], "Preview unavailable: the verified dataset receipt is unavailable."
    if source:
        identity = hashlib.sha256(
            f"source-index-v3\n{receipt.data_signature}\n{receipt.dataset_sha256}\n{dataset_path}".encode()
        ).hexdigest()
        cache = Path(receipt_path).parent / ".dataset-previews" / f"{identity}.json"
        return await _source_index_preview(dataset_path=dataset_path, identity=identity, cache=cache,
                                           source=source, counts=source_counts, info=info)
    cache_key = f"v1\n{receipt.data_signature}\n{receipt.dataset_sha256}\n{dataset_path}"
    identity = hashlib.sha256(cache_key.encode()).hexdigest()
    cache = Path(receipt_path).parent / ".dataset-previews" / f"{identity}.json"
    try:
        cached = json.loads(cache.read_text(encoding="utf-8"))
        rows = cached["rows"]
        if cached.get("identity") == identity and isinstance(rows, list) and len(rows) <= 100 \
                and all(isinstance(row, dict) for row in rows):
            if source_counts is not None:
                source_counts.update(cached.get("source_counts", {}))
            return rows, ""
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if info is None:
        return [], "Preview unavailable: no connection to the dataset host is available."
    command = shlex.join(["python3", "-c", _REMOTE_READ, dataset_path, source])
    result = await _ssh(info, command, timeout_seconds=15, stdout_limit=2_000_000)
    if not result.get("ok"):
        return [], "Preview unavailable: the dataset host could not be reached or the read timed out."
    if result.get("stdout_truncated"):
        return [], "Preview unavailable: the sample exceeded the preview size limit."
    try:
        body = json.loads(result["stdout"])
        reason = body.get("error")
        if reason:
            messages = {
                "missing": "the dataset file is no longer present on the remote host",
                "permission": "the remote dataset file is not readable with the assigned connection",
                "unreadable": "the dataset contains an unreadable or oversized record",
            }
            return [], f"Preview unavailable: {messages.get(reason, 'the remote read failed')}."
        rows = body["rows"]
        if not isinstance(rows, list) or len(rows) > 100 or not all(isinstance(row, dict) for row in rows):
            raise ValueError("invalid sample")
    except (ValueError, KeyError, TypeError, AttributeError):
        return [], "Preview unavailable: the remote host returned an invalid sample."
    if source_counts is not None:
        source_counts.update(body.get("source_counts", {}))
    try:
        _write_json_atomic(cache, {"identity": identity, "rows": rows, "source_counts": body.get("source_counts", {})})
    except OSError:
        # The current response can still show the sample if the cache is unwritable.
        pass
    return rows, ""


# One build per dataset per API process, shared by concurrent source/page clicks.
# The persisted index is shared across processes and remains usable after release.
_INDEX_TASKS: dict[str, Any] = {}


def _load_source_index(path: Path, identity: str):
    try:
        body = json.loads(path.read_text(encoding='utf-8'))
        if body.get('identity') == identity and isinstance(body.get('sources'), dict):
            return body
    except (OSError, ValueError, TypeError):
        pass
    return None


def _select_source(body, source, counts):
    if counts is not None:
        counts.update(body.get('source_counts', {}))
    rows = body.get('sources', {}).get(source, [])
    if rows:
        return rows, ''
    if body.get('unknown_rows') and not body.get('sources'):
        return [], 'Source provenance is not recorded in this dataset; a per-source preview is unavailable.'
    if not body.get('complete'):
        return [], 'Source preview unavailable within the bounded scan. Counts are not yet available.'
    if source in body.get('source_counts', {}):
        return [], 'This source exceeds the preview sampling limit.'
    return [], 'No rows match this source in the prepared dataset.'


async def _source_index_preview(*, dataset_path, identity, cache, source, counts, info=None, local=False):
    import asyncio
    from zevo.engine import source_preview_reader
    cached = await asyncio.to_thread(_load_source_index, cache, identity)
    if cached is not None:
        return _select_source(cached, source, counts)

    async def build():
        if local:
            body = await asyncio.to_thread(source_preview_reader.read_source_index, dataset_path)
        else:
            if info is None:
                return {'error': 'connection'}
            script = Path(source_preview_reader.__file__).read_text(encoding='utf-8')
            result = await _ssh(info, shlex.join(['python3', '-c', script, dataset_path]),
                                timeout_seconds=30, stdout_limit=8_000_000)
            if not result.get('ok') or result.get('stdout_truncated'):
                return {'error': 'connection'}
            try:
                body = json.loads(result['stdout'])
            except (ValueError, KeyError):
                return {'error': 'unreadable'}
        if not isinstance(body, dict) or not isinstance(body.get('sources', {}), dict):
            return {'error': 'unreadable'}
        if not body.get('error'):
            body['identity'] = identity
            try:
                await asyncio.to_thread(_write_json_atomic, cache, body)
            except OSError:
                pass
        return body

    key = str(cache)
    task = _INDEX_TASKS.get(key)
    if task is None:
        task = asyncio.create_task(build())
        _INDEX_TASKS[key] = task
        task.add_done_callback(lambda done: _INDEX_TASKS.pop(key, None))
    body = await asyncio.shield(task)
    if body.get('error'):
        reason = {
            'connection': 'the dataset host could not be reached or the scan timed out',
            'missing': 'the dataset file is no longer available',
            'permission': 'the dataset is not readable',
            'unsupported_format': 'this file format does not support source previews',
            'format_limit': 'this JSON array exceeds the bounded preview limit',
            'source_limit': 'the dataset exceeds the source index limit',
        }.get(body['error'], 'the dataset contains an unreadable or oversized record')
        return [], f'Preview unavailable: {reason}.'
    return _select_source(body, source, counts)


async def local_training_source_preview(*, dataset_path: str, source: str, source_counts: dict):
    import asyncio
    path = Path(dataset_path)
    try:
        stat = await asyncio.to_thread(path.stat)
    except OSError:
        return [], 'Preview unavailable: the dataset file is not readable.'
    identity = hashlib.sha256(f'source-index-v3\n{path}\n{stat.st_size}\n{stat.st_mtime_ns}'.encode()).hexdigest()
    cache = path.parent / '.dataset-previews' / f'{identity}.json'
    return await _source_index_preview(dataset_path=dataset_path, identity=identity, cache=cache,
                                       source=source, counts=source_counts, local=True)
