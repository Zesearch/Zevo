"""Disposable Parquet conversion process; no DB or API event loop."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    from zevo.engine.remote_datasets import (
        _write_parquet_csv, _ParquetUnavailable, MaterializeError,
    )
    request = json.load(sys.stdin)
    request["shard_paths"] = [Path(p) for p in request["shard_paths"]]
    try:
        result = _write_parquet_csv(**request)
    except (_ParquetUnavailable, MaterializeError) as exc:
        print(json.dumps({"error_type": type(exc).__name__, "message": str(exc)}), flush=True)
    else:
        print(json.dumps({"result": result}), flush=True)


if __name__ == "__main__":
    main()
