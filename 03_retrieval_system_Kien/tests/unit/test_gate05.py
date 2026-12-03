"""Regression tests for the two MS04 findings."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from bird_cbir.adapters.mock import MockRepository
from bird_cbir.fusion import fuse, load_profiles, resolve_profile
from bird_cbir.models import FeatureValue, GallerySnapshot
from bird_cbir.validators import validate_bundle

CONFIG = Path(__file__).parents[2] / "config/profiles.mock.json"


@pytest.mark.parametrize("weights,valid", [
    ([1, 2, 3, 4], True), ([1, 1, 1, 1], True),
    ([0, 1, 1, 1], False), ([-1, 1, 1, 1], False),
    ([float("nan"), 1, 1, 1], False), ([float("inf"), 1, 1, 1], False),
    ([5e-324] * 4, True), ([5e-324, 1, 1, 1], False),
    ([5e-324, 1e308, 1, 1], False), ([1e-300, 1e20, 1, 1], True),
    ([1e308, 1e308, 1, 1], False),
])
def test_q04_01_weights(tmp_path, snapshot, weights, valid):
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    for term, weight in zip(data["profiles"][1]["groups"], weights, strict=True):
        term["weight"] = weight
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    if not valid:
        with pytest.raises((ValueError, OverflowError)):
            load_profiles(path)
        return
    config = load_profiles(path)
    record = snapshot.records[0]
    for query in (record, replace(record, groups={
        **record.groups, "morphology": FeatureValue("MISSING", None, "TEST")
    })):
        effective = resolve_profile(config.profiles["FUSION4"], validate_bundle(query, snapshot.spec))
        assert len(effective.terms) == len(effective.weights)
        assert all(weight > 0 for weight in effective.weights)
        assert sum(effective.weights) == pytest.approx(1)
        score, contributions = fuse({term.group: 0.5 for term in effective.terms}, effective)
        assert len(contributions) == len(effective.terms)
        assert score == pytest.approx(sum(contributions)) == pytest.approx(0.5)


@pytest.mark.parametrize("invalid", [None, 9, "wrong", {"image_id": "bad"}])
def test_q04_02_mixed_rows_remain_available(snapshot, invalid):
    before, after = snapshot.records[:2]
    repo = MockRepository(replace(snapshot, records=(before, invalid, after)))
    result = repo.open_snapshot("mock-v1")
    assert isinstance(result, GallerySnapshot)
    assert result.records == (before, invalid, after)


def test_q04_02_preserves_duplicate_and_snapshot_problem(snapshot):
    before = snapshot.records[0]
    broken = replace(snapshot, records=(before, None, before))
    assert MockRepository(broken).open_snapshot("mock-v1").code == "SNAPSHOT_INVALID"
    assert MockRepository(None).open_snapshot("mock-v1").code == "SNAPSHOT_INVALID"
    assert MockRepository(replace(snapshot, spec=None)).open_snapshot("mock-v1").code == "SNAPSHOT_INVALID"
