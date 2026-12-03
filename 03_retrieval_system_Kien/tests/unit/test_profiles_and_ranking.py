import json
from dataclasses import replace
from pathlib import Path

import pytest

from bird_cbir.fusion import fuse, load_profiles, resolve_profile
from bird_cbir.models import FeatureValue
from bird_cbir.validators import validate_bundle

PROFILE = Path(__file__).parents[2] / "config/profiles.mock.json"


@pytest.mark.parametrize("defect", ["missing", "extra", "negative", "zero", "bool", "nan", "inf", "overflow", "tau", "no-groups"])
def test_invalid_profile_weight_and_shape(tmp_path, defect):
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    groups = data["profiles"][1]["groups"]
    if defect == "missing":
        del groups[0]["weight"]
    elif defect == "extra":
        groups[0]["unexpected"] = 1
    elif defect == "overflow":
        for group in groups:
            group["weight"] = 1e308
    elif defect == "no-groups":
        groups.clear()
    elif defect == "tau":
        groups[2]["tau"] = 0
    else:
        groups[0]["weight"] = {"negative": -1, "zero": 0, "bool": True, "nan": float("nan"), "inf": float("inf")}[defect]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises((ValueError, OverflowError)):
        load_profiles(path)


def test_fallback_uses_request_weights_and_tau(tmp_path, snapshot):
    data = json.loads(PROFILE.read_text(encoding="utf-8"))
    for index, term in enumerate(data["profiles"][1]["groups"]):
        term["weight"] = index + 1
    data["profiles"][1]["groups"][2]["tau"] = 3
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    profiles = load_profiles(path).profiles
    original = snapshot.records[0]
    record = replace(original, groups={**original.groups, "morphology": FeatureValue("MISSING", None, "NO_RATIO")})
    valid = validate_bundle(record, snapshot.spec)
    profile = resolve_profile(profiles["FUSION4"], valid)
    assert profile.reason == "NO_RATIO" and profile.weights == (1/6, 2/6, 3/6)
    assert profile.terms[-1].tau == 3
    direct = resolve_profile(profiles["FUSION3"], valid)
    assert direct.reason is None and direct.weights == (1/3,) * 3
    score, terms = fuse({"hsv": 1, "lbp": .5, "hu": 0}, profile)
    assert terms == (1/6, 1/6, 0) and score == 1/3
    for bad in ({}, {"hsv": 2, "lbp": .5, "hu": 0}, {"hsv": 1, "lbp": float("nan"), "hu": 0}):
        with pytest.raises(ValueError):
            fuse(bad, profile)
