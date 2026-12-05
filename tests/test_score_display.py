from copy import deepcopy

from zevo.api.score_display import single_benchmark_history


def test_single_benchmark_history_preserves_raw_history_and_exposes_both_lanes():
    history = [{"iteration": 0, "score": 218 / 634, "test_score": 0}]
    before = deepcopy(history)
    contract = {
        "validation_sets": [{"name": "Code-R1-val-634", "metric": "pass@1"}],
        "test_sets": [{"name": "Test loss", "metric": "loss", "metric_direction": "min"}],
    }
    row = single_benchmark_history(history, contract)[0]
    assert row["validation_scores"] == {"Code-R1-val-634": 218 / 634}
    assert row["validation_metrics"] == {"Code-R1-val-634": "pass@1"}
    assert row["test_scores"] == {"Test loss": 0}
    assert row["test_metric_directions"] == {"Test loss": "min"}
    assert history == before


def test_never_infers_components_from_multi_member_or_unknown_contract():
    history = [{"score": 0.5}]
    member = {"name": "A", "metric": "accuracy"}
    for members in ([], [member, {**member, "name": "B"}], [{}]):
        assert single_benchmark_history(history, {"validation_sets": members}) == history


def test_existing_scores_and_missing_or_invalid_aggregate_are_unchanged():
    contract = {"validation_sets": [{"name": "A", "metric": "accuracy"}]}
    history = [{"score": 0.5, "validation_scores": {"A": 0.4}}, {}, {"score": None}]
    assert single_benchmark_history(history, contract) == history
    for score in (float("nan"), float("inf"), True):
        assert "validation_scores" not in single_benchmark_history([{"score": score}], contract)[0]
