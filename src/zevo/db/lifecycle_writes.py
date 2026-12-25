"""Merge only the lifecycle paths a writer changed, under the Run row lock."""
from copy import deepcopy

from sqlalchemy import event, inspect, select
from sqlalchemy.orm import Session, attributes

_BASE = "zevo_lifecycle_base"
_MISSING = object()


class LifecycleConflict(ValueError):
    """Concurrent writers changed the same value; reload instead of overwriting."""


def merge_changes(base, local, current, path=()):
    if local == base:
        return deepcopy(current) if current is not _MISSING else _MISSING
    if current == base or current == local:
        return deepcopy(local) if local is not _MISSING else _MISSING
    if all(isinstance(v, dict) for v in (base, local, current)):
        result = {}
        for key in base.keys() | local.keys() | current.keys():
            value = merge_changes(base.get(key, _MISSING), local.get(key, _MISSING),
                                  current.get(key, _MISSING), (*path, key))
            if value is not _MISSING:
                result[key] = value
        return result
    raise LifecycleConflict("Concurrent Run lifecycle update at " + ".".join(path)
                            + "; reload current state before retrying")


def register(run_class):
    def remember(target, context, attrs=None):
        if (attrs is None or "lifecycle" in attrs) and "lifecycle" not in inspect(target).unloaded:
            inspect(target).info[_BASE] = deepcopy(target.lifecycle)

    event.listen(run_class, "load", remember)
    event.listen(run_class, "refresh", remember)

    @event.listens_for(Session, "before_flush")
    def protect(session, flush_context, instances):
        runs = sorted((r for r in session.dirty if isinstance(r, run_class)
                       and inspect(r).attrs.lifecycle.history.has_changes()), key=lambda r: r.id)
        for run in runs:
            state = inspect(run)
            if _BASE not in state.info:
                raise LifecycleConflict("Run lifecycle baseline unavailable; reload before writing")
            connection = session.connection(bind_arguments={"mapper": run_class})
            row = connection.execute(select(run_class.lifecycle).where(
                run_class.id == run.id).with_for_update()).one()
            latest = row[0]
            merged = merge_changes(state.info[_BASE], run.lifecycle, latest)
            # Rebase ORM history as well as the value: concurrent additions must
            # not be interpreted as this writer's deletions on its next flush.
            attributes.set_committed_value(run, "lifecycle", deepcopy(latest))
            state.info[_BASE] = deepcopy(latest)
            run.lifecycle = merged

    @event.listens_for(Session, "after_flush_postexec")
    def remember_flush(session, flush_context):
        for run in session.identity_map.values():
            if isinstance(run, run_class) and "lifecycle" not in inspect(run).unloaded:
                inspect(run).info[_BASE] = deepcopy(run.lifecycle)
