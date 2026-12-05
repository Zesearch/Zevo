"""Read-only score projections for dashboard history."""

import math


def single_benchmark_history(history: list, holdout: dict) -> list:
    """Expose scalar scores as a named row only for an explicit singleton suite.

    The frozen contract, not the number of available prediction artifacts,
    determines suite membership. Existing component scores always win.
    """
    result = []
    for original in history:
        entry = dict(original)
        for lane, score_key in (("validation", "score"), ("test", "test_score")):
            members = holdout.get(f"{lane}_sets") or []
            score = entry.get(score_key)
            if (
                entry.get(f"{lane}_scores")
                or len(members) != 1
                or not isinstance(members[0], dict)
                or isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
            ):
                continue
            member = members[0]
            name = member.get("name")
            metric = member.get("metric")
            if not name or not metric:
                continue
            entry[f"{lane}_scores"] = {name: score}
            entry[f"{lane}_metrics"] = {name: metric}
            entry[f"{lane}_metric_directions"] = {
                name: member.get("metric_direction") or "max",
            }
        result.append(entry)
    return result
