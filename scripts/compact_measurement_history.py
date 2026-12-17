"""Move a quiescent Run's legacy measurement history to durable artifacts.

Run with PYTHONPATH=src python scripts/compact_measurement_history.py RUN_ID.
Default is read-only; --apply writes immutable files, verifies them and commits
the compact index under a Run lock. Keep the Run paused until migration ends.
"""
import argparse
import asyncio
import json

from sqlalchemy import select
from zevo.db import get_session_factory, Run, HeartbeatRun, Ticket
from zevo.engine.run.measurement_storage import compact_history, KEY


async def migrate(run_id, apply=False):
    async with get_session_factory()() as db:
        run = await db.scalar(select(Run).where(Run.id == run_id).with_for_update())
        if run is None:
            raise ValueError("Run not found")
        if apply:
            if run.status in {"running", "planning"}:
                raise ValueError("Pause the Run before migrating history")
            if await db.scalar(select(HeartbeatRun.id).join(Ticket).where(
                    Ticket.run_id == run_id, HeartbeatRun.finished_at.is_(None)).limit(1)):
                raise ValueError("Wait for active heartbeats to finish before migrating")
        before = len(json.dumps(run.lifecycle or {}))
        history = len(json.dumps((run.lifecycle or {}).get(KEY, [])))
        changed = compact_history(run) if apply else False
        after = len(json.dumps(run.lifecycle or {}))
        if apply:
            await db.commit()
        print(json.dumps({"run_id": run_id, "applied": apply, "changed": changed,
                          "before_bytes": before, "history_bytes": history, "after_bytes": after}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    asyncio.run(migrate(args.run_id, args.apply))
