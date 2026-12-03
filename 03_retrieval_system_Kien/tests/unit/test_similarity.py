import json
from pathlib import Path

import pytest

from bird_cbir.similarity import FeatureError, distance, prepare_histogram, to_score

GOLDEN = json.loads((Path(__file__).parents[1] / "fixtures/mock/similarity.golden.json").read_text())


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda case: case["id"])
def test_golden_distance_and_score(case):
    a, b = case["a"], case["b"]
    if case["encoding"]:
        a, b = [prepare_histogram(vector, case["encoding"]) for vector in (a, b)]
    metric = case["metric"]
    d = distance(metric, a, b)
    assert d == pytest.approx(case["d"], abs=1e-12, rel=0)
    assert d == distance(metric, b, a) and d >= 0
    assert distance(metric, a, a) == 0
    assert to_score(metric, 0, case["tau"]) == 1
    score = to_score(metric, d, case["tau"])
    assert 0 <= score <= 1
    assert score == pytest.approx(case["s"], abs=1e-12, rel=0)


@pytest.mark.parametrize("tau", [None, 0, -1, float("inf"), float("nan"), True, "1"])
def test_reject_invalid_tau(tau):
    with pytest.raises(FeatureError, match="INVALID_TAU"):
        to_score("hu_l1", 1, tau)


@pytest.mark.parametrize(("metric", "a", "b", "code"), [
    ("hist_l1", [1, 0], [1], "DIMENSION_MISMATCH"),
    ("hist_l1", [1, 0], [2, 1], "INVALID_HISTOGRAM"),
    ("hist_l1", [1, 0], [1.1, -0.1], "INVALID_HISTOGRAM"),
    ("hu_l1", [0] * 6, [0] * 6, "DIMENSION_MISMATCH"),
    ("ratio_abs", [-1], [1], "INVALID_RATIO"),
    ("ratio_abs", [1, 1], [1, 1], "DIMENSION_MISMATCH"),
    ("ratio_abs", [True], [1], "INVALID_TYPE"),
    ("hu_l1", [1e308] * 7, [-1e308] * 7, "NUMERIC_ERROR"),
    ("hu_l1", [1e308] * 7, [0] * 7, "NUMERIC_ERROR"),
])
def test_reject_invalid_metric_input(metric, a, b, code):
    with pytest.raises(FeatureError, match=code):
        distance(metric, a, b)


def test_histogram_rounding_tolerance_has_limit():
    assert to_score("hist_l1", 2 + 1e-13) == 0
    with pytest.raises(FeatureError, match="NUMERIC_ERROR"):
        to_score("hist_l1", 2 + 1e-10)
    with pytest.raises(FeatureError, match="INVALID_DISTANCE"):
        to_score("hist_l1", -1)


def test_score_avoids_intermediate_overflow():
    assert to_score("hu_l1", 1e308, 0.1) == pytest.approx(1e-309, rel=1e-12, abs=0)
    assert to_score("hu_l1", 1e308, 1e308) == 0.5
    assert to_score("hu_l1", 1e308, 5e-324) == 0.0
