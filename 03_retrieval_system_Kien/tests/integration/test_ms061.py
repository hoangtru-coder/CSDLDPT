"""Reproduce the five independent findings on the actual project entry points."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
from shutil import copytree

from jsonschema import Draft202012Validator
import pytest

from bird_cbir import demo
from bird_cbir.evaluation import check_splits
from bird_cbir.readiness import inspect_samples

PROJECT = Path(__file__).parents[2]
RUN = runpy.run_path(str(PROJECT / "scripts/run_evaluation.py"))
DATA = PROJECT / "tests/fixtures/evaluation"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("case", "expected"), [
    ("missing-hsv", "CONTRACT_SAMPLE_FAIL"), ("dimension", "CONTRACT_SAMPLE_FAIL"),
    ("invalid-hsv", "CONTRACT_SAMPLE_FAIL"), ("nan", "CONTRACT_SAMPLE_FAIL"),
    ("infinity", "CONTRACT_SAMPLE_FAIL"), ("gallery-missing", "CONTRACT_SAMPLE_FAIL"),
    ("version", "CONTRACT_SAMPLE_FAIL"), ("metadata", "CONTRACT_SAMPLE_FAIL"),
    ("empty-definition", "CONTRACT_SAMPLE_FAIL"), ("parity-mismatch", "CONTRACT_SAMPLE_FAIL"),
    ("healthy", "CONTRACT_SAMPLE_PASS"),
])
def test_q06_01_required_sample_gate(fixture_dir, case, expected):
    schema, gallery, query, spec = [read(fixture_dir / name) for name in (
        "cbir.schema.json", "gallery.mock.json", "query-features.mock.json", "feature-spec.mock.json"
    )]
    if case == "missing-hsv":
        query["groups"]["hsv"] = {"state": "MISSING", "values": None, "reason": "OCCLUDED"}
    if case == "dimension":
        query["groups"]["hsv"]["values"] = [1]
    if case == "invalid-hsv":
        query["groups"]["hsv"] = {"state": "INVALID", "values": None, "reason": "MALFORMED"}
    if case in {"nan", "infinity"}:
        query["groups"]["hsv"]["values"] = [float(case if case == "nan" else "inf"), 0]
    if case == "gallery-missing":
        gallery["records"][0]["groups"]["hsv"] = {"state": "UNSUPPORTED", "values": None, "reason": "NO_HSV"}
    if case == "version":
        query["feature_version"] = "mock-other"
    if case == "metadata":
        del query["metadata"]
    if case == "empty-definition":
        spec["groups"]["hsv"]["definition"] = {}
        gallery["spec"] = deepcopy(spec)
    if case == "parity-mismatch":
        query["groups"]["hsv"]["values"] = [0.5, 0.5]
    result = inspect_samples(schema, gallery, query, spec, fixture_dir / "media")
    assert result["status"] == expected


@pytest.mark.parametrize(("feature", "state", "profile", "expected", "effective"), [
    ("morphology", "MISSING", "FUSION4", True, "FUSION3"),
    ("morphology", "UNSUPPORTED", "FUSION4", True, "FUSION3"),
    ("morphology", "INVALID", "FUSION4", False, "FUSION4"),
    ("lbp", "MISSING", "FUSION4", False, "FUSION4"),
    ("hsv", "MISSING", "FUSION3", False, "FUSION3"),
    (None, None, "UNKNOWN", False, None),
])
def test_q06_01_effective_profile(fixture_dir, feature, state, profile, expected, effective):
    schema, gallery, query, spec = [read(fixture_dir / name) for name in (
        "cbir.schema.json", "gallery.mock.json", "query-features.mock.json", "feature-spec.mock.json"
    )]
    if feature:
        query["groups"][feature] = {"state": state, "values": None, "reason": "TEST"}
    result = inspect_samples(schema, gallery, query, spec, fixture_dir / "media", profile=profile)
    assert result["effective_profile"] == effective
    assert (result["status"] == "CONTRACT_SAMPLE_PASS") is expected
    if effective == "FUSION3" and expected:
        assert result["active_groups"] == ["hsv", "lbp", "hu"]


@pytest.mark.parametrize("explicit", [False, True])
def test_q06_02_default_and_explicit_exports(fixture_dir, tmp_path, explicit):
    out = tmp_path / "run"
    if explicit:
        RUN["run"](DATA, out, include_trace=True)
    else:
        RUN["run"](DATA, out)
    validator = Draft202012Validator(read(fixture_dir / "cbir.schema.json"))
    for row in RUN["strict_read"](out / "responses.json"):
        response = row["response"]
        validator.validate(response)
        if response["kind"] == "SearchResult":
            assert response["trace"]["query"]["query_id"] == response["query_id"]


def test_q06_03_loader_uses_gallery_duplicate_group(tmp_path, monkeypatch):
    copytree(DATA, tmp_path / "data")
    data = tmp_path / "data"
    gallery_path = tmp_path / "fixtures/mock/gallery.mock.json"
    copytree(PROJECT / "tests/fixtures/mock", gallery_path.parent)
    gallery = read(gallery_path)
    gallery["records"][0]["metadata"]["duplicate_group"] = "synthetic-easy"
    gallery_path.write_text(json.dumps(gallery), encoding="utf-8")
    lock = read(data / "experiment.json")
    lock["sha256"]["gallery"] = sha256(gallery_path.read_bytes()).hexdigest()
    (data / "experiment.json").write_text(json.dumps(lock), encoding="utf-8")
    monkeypatch.setitem(RUN["load_experiment"].__globals__, "FIXTURES", tmp_path / "fixtures")
    with pytest.raises(ValueError, match=r"duplicate_group.*synthetic-easy.*gallery.*test"):
        RUN["load_experiment"](data)


@pytest.mark.parametrize("key", ["sha256", "duplicate_group"])
def test_q06_03_validation_and_test_leakage(key):
    with pytest.raises(ValueError, match=r"left.*validation.*right.*test"):
        check_splits([{"image_id":"left", "split":"validation", key:"identical"},
                      {"image_id":"right", "split":"test", key:"identical"}])


def test_q06_03_reports_independent_duplicate_groups_and_missing_evidence():
    entries = [{"image_id": k, "split": split, "sha256": digest, "duplicate_group": group}
               for k, split, digest, group in [("a", "gallery", "hash-a", "g1"),
                                               ("b", "gallery", "hash-b", "g1"),
                                               ("v", "validation", "hash-v", "g2"),
                                               ("t", "test", "hash-t", "g3")]]
    assert check_splits(entries)["status"] == "PASS"
    entries[0].pop("duplicate_group")
    result = check_splits(entries)
    assert result["status"] == "UNVERIFIED"
    assert result["missing_duplicate_group"] == [{"image_id": "a", "split": "gallery"}]


@pytest.mark.parametrize("invalid", [True, {}, 4, ""])
def test_q06_03_rejects_malformed_metadata(invalid):
    with pytest.raises(ValueError, match="Invalid split key"):
        check_splits([{"image_id":"a", "split":"gallery", "duplicate_group":invalid}])


def test_q06_03_self_match_is_filtered_offline(snapshot):
    from bird_cbir.evaluation import eligible_references
    from bird_cbir.models import Upload

    id_match, byte_match = snapshot.records[:2]
    upload = Upload("valid.png", "image/png", b"", id_match.image_id)
    remaining = eligible_references(snapshot, upload, byte_match.content_sha256)
    assert {id_match.image_id, byte_match.image_id}.isdisjoint(remaining)


@pytest.mark.parametrize("corrupt", [False, True])
def test_q05_media_and_roi_use_actual_app(monkeypatch, corrupt):
    from streamlit.testing.v1 import AppTest
    from bird_cbir import app

    real = demo.resolve_media
    requested = []
    def resolve(uri, data, **kwargs):
        requested.append(uri)
        if corrupt and uri == "mock://media/A.png":
            return b"not an image"
        return real(uri, data, **kwargs)

    monkeypatch.setattr(demo, "resolve_media", resolve)
    ui = AppTest.from_file(app.__file__, default_timeout=20).run()
    ui.button[0].click().run()
    assert not ui.exception
    result = ui.session_state["search_run"][1]
    assert result.hits[0].image_id == "bird-A" and result.hits[0].score == 1
    if corrupt:
        assert any("Ảnh không khả dụng · bird-A" in warning.value for warning in ui.warning)
    assert result.trace.query.preprocessed_uri in requested
    assert len(ui.get("download_button")) == 2
