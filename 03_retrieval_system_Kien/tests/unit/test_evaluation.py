from fractions import Fraction
import json
from pathlib import Path

import pytest

from bird_cbir.evaluation import aggregate, check_splits, eligible_references, latency_summary, metrics_at_k
from bird_cbir.models import Upload

FIXTURE = Path(__file__).parents[1] / "fixtures/evaluation"
cases = json.loads((FIXTURE / "golden-metrics.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", cases, ids=lambda c: c["id"])
def test_fraction_golden(case):
    ranks = tuple(map(str, range(len(case["ranked"]))))
    labels = dict(zip(ranks, case["ranked"], strict=True))
    unseen = case["R"] - sum(labels.values())
    labels.update({f"other-{i}": 1 for i in range(unseen)})
    out = metrics_at_k(ranks, labels, labels, complete=True)
    for observed, expected in zip((out.precision, out.recall, out.f1, out.ap), case["expected"], strict=True):
        if expected is None:
            assert observed is None
        else:
            assert observed == pytest.approx(float(Fraction(expected)), abs=1e-12, rel=0)


def test_missing_and_partial_and_failure():
    eligible = ["A", "B"]
    assert metrics_at_k(["A"], eligible, None).status == "MISSING_GROUND_TRUTH"
    unknown = metrics_at_k(["A"], eligible, {"B": 1})
    assert unknown.precision is None and unknown.status == "UNJUDGED_HIT"
    pooled = metrics_at_k(["A"], eligible, {"A": 1})
    assert pooled.precision == .2 and pooled.recall is None and pooled.ap is None
    failed = metrics_at_k([], eligible, {"A": 1, "B": 0}, complete=True, failed=True)
    assert (failed.precision, failed.recall, failed.f1, failed.ap) == (0, 0, 0, 0)
    assert failed.status == "FAILED_WITH_GROUND_TRUTH"


@pytest.mark.parametrize(("ranked", "eligible", "labels", "complete"), [
    (["A","A"], ["A"], {"A":1}, True),
    (["A"], ["A","A"], {"A":1}, True),
    (["B"], ["A"], {"A":1}, True),
    (["A"], ["A"], {"A":True}, True),
    (["A"], ["A"], {"A":2}, True),
    (["A"], ["A","B"], {"A":1}, True),
    (["A"], ["A"], {"A":1,"B":0}, False),
])
def test_invalid_ranking_or_judgment(ranked, eligible, labels, complete):
    with pytest.raises(ValueError):
        metrics_at_k(ranked, eligible, labels, complete=complete)


def test_aggregate_does_not_turn_unavailable_into_zero():
    base = {"requested_profile": "FUSION4", "cohort": "visual", "short": False, "failed": False,
            "precision": .4, "recall": .5, "f1": .4, "coverage": .9}
    rows = [
        {**base, "coverage_mode": "DEGRADED", "ap": .6},
        {**base, "coverage_mode": "REQUESTED", "ap": None},
        {**base, "coverage_mode": "FAILED", "ap": 0, "failed": True},
    ]
    all_profiles = next(r for r in aggregate(rows) if r["cohort"] == r["coverage_mode"] == "ALL")
    assert all_profiles["map"] == .3 and all_profiles["map_n"] == 2
    assert (all_profiles["queries"], all_profiles["degraded"], all_profiles["failed"]) == (3,1,1)


@pytest.mark.parametrize("key", ["sha256", "duplicate_group"])
def test_cross_split_rejected(key):
    first = {"image_id": "A", "split": "gallery", key: "same"}
    with pytest.raises(ValueError, match="leakage"):
        check_splits([first, {"image_id": "B", "split": "test", key: "same"}])


def test_eligible_excludes_source_and_exact_bytes(snapshot):
    first, second = snapshot.records[:2]
    upload = Upload("demo.png", "image/png", b"0", first.image_id)
    eligible = eligible_references(snapshot, upload, second.content_sha256)
    assert first.image_id not in eligible and second.image_id not in eligible
    assert len(eligible) == len(snapshot.records) - 2


def test_latency_nearest_rank_minimum():
    assert latency_summary([]) == {"n": 0, "median_ms": None, "p95_ms": None}
    assert latency_summary([1,2])["p95_ms"] is None
    assert latency_summary(range(1,21)) == {"n": 20, "median_ms": 10.5, "p95_ms": 19}
