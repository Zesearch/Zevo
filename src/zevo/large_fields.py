"""Dataset-independent, lossless storage for oversized CSV cells.

Use the existing separately mounted Test/Validation blob stores. References
are internal: external scorers and inference inputs receive ordinary CSV.
Legacy code-answer references remain readable during migration.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import os
from pathlib import Path
from uuid import uuid4

from zevo.code_benchmarks import (
    _answer_prefix, _answer_root, _rehome_token, _store_code_answer_chunks,
    _token_parts, CodeAnswerScope,
)

DEFAULT_THRESHOLD_BYTES = 20 * 1024 * 1024
PROJECTION_VERSION = "large_fields_v1"
PREFIX = "zevo-large-field:"


def threshold_bytes() -> int:
    value = int(os.environ.get("ZEVO_LARGE_FIELD_BYTES", DEFAULT_THRESHOLD_BYTES))
    if value <= 0:
        raise ValueError("ZEVO_LARGE_FIELD_BYTES must be positive")
    return value


def legacy_token(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    if value.startswith(PREFIX):
        pieces = value[len(PREFIX):].split(":")
        if len(pieces) != 3 or pieces[0] not in {"test", "validation"} or pieces[1] != "v1":
            raise ValueError("invalid large-field reference")
        token = _answer_prefix(pieces[0]) + pieces[2]
        _token_parts(token)  # validate digest; never accept a path from a cell
        return token
    return value if _token_parts(value) is not None else None


def _generic(token: str) -> str:
    scope, digest = _token_parts(token)
    return f"{PREFIX}{scope}:v1:{digest}"


def store_buffer(raw: object, *, scope: CodeAnswerScope) -> str:
    view = memoryview(raw)
    def chunks():
        for start in range(0, len(view), 1024 * 1024):
            yield view[start:start + 1024 * 1024]
    return _generic(_store_code_answer_chunks(chunks, scope=scope))


def externalize(value: object, *, scope: CodeAnswerScope) -> str:
    """Return the same CSV cell text, or a reference above the UTF-8 budget."""
    token = legacy_token(value)
    if token is not None:
        return _generic(_rehome_token(token, scope=scope))
    def chunks():
        pieces = (json.JSONEncoder(ensure_ascii=False).iterencode(value)
                  if isinstance(value, (dict, list)) else ["" if value is None else str(value)])
        for piece in pieces:
            for start in range(0, len(piece), 256 * 1024):
                yield piece[start:start + 256 * 1024].encode("utf-8")
    size = 0
    small = []
    for chunk in chunks():
        size += len(chunk)
        if size > threshold_bytes():
            return _generic(_store_code_answer_chunks(chunks, scope=scope))
        small.append(chunk)
    return b"".join(small).decode("utf-8")


def text_chunks(value: str):
    token = legacy_token(value)
    if token is None:
        yield value
        return
    scope, digest = _token_parts(token)
    path = _answer_root(scope) / f"{digest}.txt.gz"
    try:
        with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
            while chunk := handle.read(256 * 1024):
                yield chunk
    except OSError as exc:
        raise ValueError(f"large-field content unavailable: {digest}") from exc


def resolve(value: object) -> object:
    if isinstance(value, str) and legacy_token(value) is not None:
        return "".join(text_chunks(value))
    return value


def rehome_csv(path: str | Path, *, scope: CodeAnswerScope, progress=None,
               temporary_path: str | Path | None = None) -> None:
    from zevo.engine.method.validation_split import _allow_large_csv_fields
    _allow_large_csv_fields()
    source = Path(path)
    # A cached CSV already in this scope needs no parse/rewrite. Scan bounded
    # byte chunks first; never load large cells merely to inspect their scope.
    other = "validation" if scope == "test" else "test"
    needles = [(PREFIX + other + ":").encode(), _answer_prefix(other).encode()]
    tail = b""
    processed = 0
    total = source.stat().st_size
    needs_rehome = False
    with source.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            data = tail + chunk
            processed += len(chunk)
            if progress:
                progress("Checking cached data", processed=processed, total=total)
            if any(needle in data for needle in needles):
                needs_rehome = True
                break
            tail = data[-128:]
    if not needs_rehome:
        return
    tmp = Path(temporary_path) if temporary_path else source.with_name(f".{source.name}.{uuid4().hex}.tmp")
    try:
        with source.open(encoding="utf-8-sig", newline="") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.reader(src)
            writer = csv.writer(dst)
            rows = 0
            for row in reader:
                writer.writerow([_generic(_rehome_token(token, scope=scope))
                                 if (token := legacy_token(cell)) else cell for cell in row])
                rows += 1
                if progress:
                    progress("Preparing dataset references", rows=max(0, rows - 1))
        os.replace(tmp, source)
    finally:
        tmp.unlink(missing_ok=True)


def restore_csv(source: str | Path, target: str | Path) -> None:
    """Expand cells a chunk at a time, without loading huge strings or rows.

    Produces the same logical CSV values for unmodified external scripts.
    The temporary file is never published if a referenced blob is missing.
    """
    from zevo.engine.method.validation_split import _allow_large_csv_fields
    _allow_large_csv_fields()
    target = Path(target)
    tmp = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with Path(source).open(encoding="utf-8-sig", newline="") as src, tmp.open("w", encoding="utf-8", newline="") as dst:
            for row in csv.reader(src):
                for index, cell in enumerate(row):
                    if index:
                        dst.write(",")
                    if legacy_token(cell) is not None:
                        dst.write('"')
                        for chunk in text_chunks(cell):
                            dst.write(chunk.replace('"', '""'))
                        dst.write('"')
                    else:
                        buffer = io.StringIO(newline="")
                        csv.writer(buffer).writerow([cell])
                        dst.write(buffer.getvalue()[:-2])
                dst.write("\r\n")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def has_references(path: str | Path) -> bool:
    if Path(path).suffix.lower() != ".csv":
        return False
    tail = b""
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            data = tail + chunk
            if b"zevo-large-field:" in data or b"zevo-code-answer:" in data:
                return True
            tail = data[-32:]
    return False
