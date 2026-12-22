"""Isolate cached CSV preparation from the API worker, with bounded telemetry."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time

log = logging.getLogger(__name__)


async def prepare_cache(*, entry: Path, identity: dict, out_dir: str, scope: str):
    from zevo.engine.remote_datasets import MaterializeError
    from zevo.engine.run.setup_progress import detail

    if not (entry / "metadata.json").is_file() or not (entry / "dataset.csv").is_file():
        return None
    detail("Preparing cached data")
    request = dict(entry=str(entry), identity=identity, out_dir=out_dir, scope=scope)
    started = time.monotonic()
    last = {}
    stderr_tail = ""
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "zevo.engine.dataset_cache_worker",
        cwd=str(Path(__file__).resolve().parents[2]),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )

    async def stderr():
        nonlocal stderr_tail, last
        while line := await proc.stderr.readline():
            text = line.decode("utf-8", "replace")
            if text.startswith("ZEVO_PROGRESS "):
                last = json.loads(text[len("ZEVO_PROGRESS "):])
                detail(**last)
            else:
                stderr_tail = (stderr_tail + text)[-1500:]

    async def exchange():
        proc.stdin.write(json.dumps(request).encode())
        await proc.stdin.drain()
        proc.stdin.close()
        output, _, _ = await asyncio.gather(proc.stdout.read(), stderr(), proc.wait())
        return output

    io_task = asyncio.create_task(exchange())
    try:
        try:
            output = await asyncio.wait_for(
                asyncio.shield(io_task),
                timeout=float(os.environ.get("ZEVO_DATASET_CONVERSION_TIMEOUT_SECONDS", "1800")),
            )
        except asyncio.TimeoutError as exc:
            raise MaterializeError("Cached dataset preparation timed out") from exc
        if proc.returncode != 0:
            termination = (signal.Signals(-proc.returncode).name if proc.returncode < 0
                           else f"exit {proc.returncode}")
            log.error("Cached dataset worker failed: %s; elapsed=%.1fs; progress=%s; stderr=%s",
                      termination, time.monotonic() - started, last, stderr_tail)
            raise MaterializeError(f"Cached dataset preparation stopped ({termination})")
        try:
            response = json.loads(output)
            if "error" in response:
                log.error("Cached dataset worker error: %s; progress=%s; stderr=%s",
                          response["error"], last, stderr_tail)
                raise MaterializeError("Cached dataset preparation failed: " + response["error"])
            result = response["result"]
            if result is not None and (not isinstance(result, list) or len(result) != 4):
                raise ValueError("invalid result")
            return tuple(result) if result is not None else None
        except (ValueError, TypeError, KeyError) as exc:
            raise MaterializeError("Cached dataset preparation returned an invalid result") from exc
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
        # Drain pipes after killing on timeout/cancellation; do not orphan workers.
        await asyncio.gather(io_task, return_exceptions=True)
        for name in (".validation.csv.copying", ".validation.csv.rehome"):
            (Path(out_dir) / name).unlink(missing_ok=True)
        log.info("Cached dataset preparation finished: exit=%s elapsed=%.1fs progress=%s",
                 proc.returncode, time.monotonic() - started, last)


def main():
    from zevo.engine.remote_datasets import _cached_materialization
    from zevo.large_fields import rehome_csv

    last_time = 0.0
    last_message = ""

    def progress(message, *, processed=0, total=0, rows=0):
        nonlocal last_time, last_message
        now = time.monotonic()
        if message == last_message and now - last_time < 0.5 and (not total or processed < total):
            return
        last_time, last_message = now, message
        print("ZEVO_PROGRESS " + json.dumps(dict(message=message, processed=processed,
              total=total, rows=rows)), file=sys.stderr, flush=True)

    request = json.load(sys.stdin)
    try:
        result = _cached_materialization(entry=Path(request["entry"]),
            identity=request["identity"], out_dir=request["out_dir"], progress=progress)
        if result is not None:
            rehome_csv(result[0], scope=request["scope"], progress=progress,
                       temporary_path=Path(request["out_dir"]) / ".validation.csv.rehome")
            progress("Cached data ready", rows=result[2])
        print(json.dumps({"result": result}), flush=True)
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"error": str(exc)}), flush=True)


if __name__ == "__main__":
    main()
