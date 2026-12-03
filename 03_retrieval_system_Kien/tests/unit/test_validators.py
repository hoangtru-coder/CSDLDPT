from dataclasses import replace
from math import fsum

import pytest

from bird_cbir.models import FeatureState, FeatureValue, Problem
from bird_cbir.validators import compare_group, validate_bundle


@pytest.mark.parametrize(("group", "values", "reason"), [
    ("hsv", [], "EMPTY_VECTOR"),
    ("hsv", [1], "DIMENSION_MISMATCH"),
    ("hsv", [0.5, 0.5, 0], "DIMENSION_MISMATCH"),
    ("hsv", [[0.5], [0.5]], "INVALID_TYPE"),
    ("hsv", "0.5,0.5", "INVALID_TYPE"),
    ("hsv", ["0.5", 0.5], "INVALID_TYPE"),
    ("hsv", [True, 0], "INVALID_TYPE"),
    ("hsv", [float("nan"), 0], "NON_FINITE"),
    ("hsv", [float("inf"), 0], "NON_FINITE"),
    ("hsv", [-float("inf"), 0], "NON_FINITE"),
    ("hsv", [10**400, 0], "NON_FINITE"),
    ("hsv", [-0.5, 1.5], "INVALID_HISTOGRAM"),
    ("hsv", [0, 0], "INVALID_HISTOGRAM"),
    ("hsv", [0.5, 0.500002], "INVALID_HISTOGRAM"),
    ("hsv", [1e308, 1e308], "INVALID_HISTOGRAM"),
    ("hu", [0] * 6, "DIMENSION_MISMATCH"),
    ("morphology", [-0.1], "INVALID_RATIO"),
])
def test_invalid_group_preserves_raw(snapshot, group, values, reason):
    record = snapshot.records[0]
    raw = FeatureValue(FeatureState.OK, values)
    invalid = replace(record, groups={**record.groups, group: raw})
    outcome = validate_bundle(invalid, snapshot.spec)
    result = outcome.groups[group]
    assert result.state == "INVALID"
    assert result.prepared is None and result.reason == reason
    assert result.raw is raw


@pytest.mark.parametrize("state", ["MISSING", "UNSUPPORTED", "INVALID"])
def test_unavailable_group_is_preserved(snapshot, state):
    record = snapshot.records[0]
    record = replace(record, groups={**record.groups, "morphology": FeatureValue(state, None, "NO_LANDMARKS")})
    outcome = validate_bundle(record, snapshot.spec)
    assert outcome.groups["morphology"].state == state
    assert outcome.groups["morphology"].prepared is None
    assert outcome.groups["morphology"].reason == "NO_LANDMARKS"
    result = compare_group(outcome, outcome, "morphology", tau=0.25)
    assert result.validation_status == ("INVALID" if state == "INVALID" else "UNAVAILABLE")
    assert result.distance is None and result.score is None


@pytest.mark.parametrize(("fields", "code"), [
    ({"contract_version": True}, "VERSION_MISMATCH"),
    ({"feature_version": "mock-v2"}, "VERSION_MISMATCH"),
    ({"image_id": " "}, "INVALID_RECORD"),
    ({"image_uri": None}, "INVALID_RECORD"),
    ({"content_sha256": "F" * 64}, "INVALID_RECORD"),
    ({"species_label": 42}, "INVALID_RECORD"),
    ({"metadata": None}, "INVALID_RECORD"),
    ({"metadata": {"value": float("nan")}}, "INVALID_RECORD"),
])
def test_invalid_bundle(snapshot, fields, code):
    result = validate_bundle(replace(snapshot.records[0], **fields), snapshot.spec)
    assert isinstance(result, Problem)
    assert result.code == code


def test_declared_l1_roundoff_is_corrected_and_retained(snapshot):
    record = snapshot.records[0]
    raw = FeatureValue("OK", [0.6, 0.40000001])
    record = replace(record, groups={**record.groups, "hsv": raw})
    group = validate_bundle(record, snapshot.spec).groups["hsv"]
    assert group.raw.values == (0.6, 0.40000001)
    assert fsum(group.prepared) == pytest.approx(1, abs=1e-15, rel=0)


@pytest.mark.parametrize("order", [("same", "same"), ("single",), ("", "b")])
def test_spec_order_metadata(snapshot, order):
    spec = snapshot.spec
    bad = replace(spec.groups["hsv"], component_order=order)
    issue = validate_bundle(snapshot.records[0], replace(spec, groups={**spec.groups, "hsv": bad}))
    assert issue.code == "SNAPSHOT_INVALID"


def test_different_order_or_encoding_cannot_be_compared(snapshot):
    spec = snapshot.spec
    record = snapshot.records[0]
    a = validate_bundle(record, spec)
    for change in (
        {"component_order": tuple(reversed(spec.groups["hsv"].component_order))},
        {"encoding": "histogram_counts"},
    ):
        alternate = replace(spec.groups["hsv"], **change)
        b = validate_bundle(record, replace(spec, groups={**spec.groups, "hsv": alternate}))
        result = compare_group(a, b, "hsv")
        assert result.error == "VERSION_MISMATCH" and result.score is None


def test_mock_cannot_enter_real_validation(snapshot):
    result = validate_bundle(snapshot.records[0], snapshot.spec, mode="REAL")
    assert result.mode == "REAL" and result.code == "VERSION_MISMATCH"


def test_missing_key_and_malformed_state(snapshot):
    record = snapshot.records[0]
    groups = dict(record.groups)
    del groups["hsv"]
    groups["lbp"] = FeatureValue("MISSING", [0, 0], None)
    validated = validate_bundle(replace(record, groups=groups), snapshot.spec)
    assert validated.groups["hsv"].reason == "MISSING_GROUP"
    assert validated.groups["lbp"].reason == "INVALID_FEATURE_STATE"
