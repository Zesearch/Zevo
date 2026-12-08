"""Read-only projection of a run's original input bindings for the UI."""
from __future__ import annotations


def input_suites(req: dict, sources: dict, holdout: dict, *, reveal_holdout: bool, classify) -> dict:
    result = {}
    for lane in ("validation", "test"):
        if lane == "test" and not reveal_holdout:
            result[lane] = []
            continue
        contract = req if lane == "validation" else holdout
        saved = [x for x in (sources.get(f"{lane}_sets") or []) if isinstance(x, dict)]
        active = [x for x in (contract.get(f"{lane}_sets") or []) if isinstance(x, dict)]
        # Older runs may keep Test on the request rather than the held-out contract.
        if lane == "test" and not active:
            active = [x for x in (req.get("test_sets") or []) if isinstance(x, dict)]
        primary = contract or req
        if not saved and not active:
            path = primary.get(f"{lane}_set") or req.get(f"{lane}_set")
            if path:
                active = [{"name": lane, "test_set": path,
                    "inference_query": primary.get(f"{lane}_inference_query") or primary.get("inference_query", ""),
                    "answer_fields": primary.get(f"{lane}_answer_fields", []),
                    "sample_submission": primary.get(f"{lane}_sample_submission", ""),
                    "evaluation_script": primary.get(f"{lane}_evaluation_script") or primary.get("evaluation_script", ""),
                    "metric": primary.get("validation_metric" if lane == "validation" else "metric", ""),
                    "metric_direction": primary.get("validation_metric_direction" if lane == "validation" else "metric_direction", "max")}]
        by_name = {str(x.get("name", "")).casefold(): x for x in active if x.get("name")}
        members = []
        for i, original in enumerate(saved or active):
            # Match by identity, never by index when named suites are reordered.
            fallback = by_name.get(str(original.get("name", "")).casefold(), {})
            if not original.get("name") and i < len(active):
                fallback = active[i]
            member = {**fallback, **original}
            name = str(member.get("name") or f"{lane} {i + 1}")
            fields = member.get("answer_fields") or []
            if isinstance(fields, str):
                fields = [fields]
            bindings = [
                {"role": "dataset", **classify(str(member.get("test_set") or ""))},
                {"role": "answer fields", "kind": "columns" if fields else "none",
                 "name": ", ".join(fields), "detail": ", ".join(fields), "remote": False, "url": ""},
                {"role": "sample submission", **classify(str(member.get("sample_submission") or ""))},
                {"role": "evaluation script", **classify(str(member.get("evaluation_script") or ""))},
            ]
            members.append({"name": name, "metric": member.get("metric", ""),
                            "inference_query": str(member.get("inference_query") or ""),
                            "metric_direction": member.get("metric_direction", "max"), "files": bindings})
        result[lane] = members
    return result
