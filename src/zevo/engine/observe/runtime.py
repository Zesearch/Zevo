"""Run wall time: concurrent work counts once, queue-only time counts zero."""
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable


_TERMINAL = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}

def _date(value):
    if not value:
        return None
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


@dataclass(frozen=True)
class QueueTiming:
    queue_seconds: float
    excluded_seconds: float
    waiting_only: bool


def queue_timing(started_at, finished_at, rows: Iterable, *, now=None) -> QueueTiming:
    """Keep raw queue latency for queue limits; exclude only idle queue time.

    Rows may be ORM objects or narrow query rows. A retained allocation is not
    proof of execution: use workload markers or scheduler observations.
    A missing EXITED event must not discard previously observed execution.
    """
    now = _date(now) or datetime.now(timezone.utc)
    start = _date(started_at)
    end = _date(finished_at) or now
    if start is None:
        return QueueTiming(0.0, 0.0, False)
    queued, executing = [], []
    pending = running = False
    for row in rows:
        if row.provider != "cluster":
            continue
        meta = getattr(row, "meta", None) or {}

        def field(name, key):
            return getattr(row, name, None) or meta.get(key)

        created = _date(row.created_at)
        ready, released = _date(row.ready_at), _date(row.released_at)
        if created:
            queued.append((max(start, created), min(end, ready or released or end)))
            pending |= ready is None and released is None
        state = str(field("scheduler_state", "scheduler_state") or "").upper()
        stage_start = _date(field("stage_start", "stage_started_at"))
        stage_exit = _date(field("stage_exit", "scheduler_event_exit_at"))
        terminal_at = _date(field("terminal_observed", "workload_terminal_observed_at"))
        terminal = state in _TERMINAL
        if terminal and terminal_at and released:
            # A historical workload can be observed again long after release.
            # That later observation must not resurrect execution during queue
            # periods. Release is an upper bound, not an allocation start.
            terminal_at = min(terminal_at, released)
        if terminal and not stage_exit and not terminal_at:
            # Older jobs predate the immutable terminal-observation timestamp.
            # Poll/release times bound completion, with polling-latency precision.
            # Use the earliest evidence, never now or a later allocation release.
            candidates = [_date(field("monitor_last", "monitor_last_at")), released]
            candidates = [value for value in candidates if value is not None]
            terminal_at = min(candidates) if candidates else None
        live = state == "RUNNING" and released is None and stage_exit is None
        per_submission = field("allocation_mode", "gpu_allocation_mode") == "per_submission"
        execution_start = stage_start or (ready if live or (terminal and per_submission) else None)
        execution_end = stage_exit or (terminal_at if terminal else None) or (end if live else None)
        if execution_start and execution_end and execution_end > execution_start:
            executing.append((max(start, execution_start), min(end, execution_end)))
        running |= bool(live and execution_start and execution_start <= now)
    queued, executing = _merge(queued), _merge(executing)
    # Both sets are disjoint internally, so their intersections cannot double
    # count concurrent jobs or duplicate allocation bookkeeping rows.
    overlap = 0.0
    i = j = 0
    while i < len(queued) and j < len(executing):
        a, b = queued[i]
        c, d = executing[j]
        overlap += max(0.0, (min(b, d) - max(a, c)).total_seconds())
        if b <= d:
            i += 1
        else:
            j += 1
    total = sum((b - a).total_seconds() for a, b in queued)
    return QueueTiming(total, max(0.0, total - overlap),
                       bool(pending and not running and not finished_at))
