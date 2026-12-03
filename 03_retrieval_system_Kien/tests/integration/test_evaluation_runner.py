from copy import deepcopy
import csv
import json
from pathlib import Path
import runpy

from jsonschema import Draft202012Validator
import pytest

from bird_cbir.readiness import inspect_samples

PROJECT = Path(__file__).parents[2]
RUN = runpy.run_path(str(PROJECT / "scripts/run_evaluation.py"))
FIXTURE = PROJECT / "tests/fixtures/evaluation"


def test_runner_deterministic_ranks_and_exports(tmp_path, fixture_dir):
    out = tmp_path / "eval"
    a = RUN["run"](FIXTURE, out, include_trace=True)
    b = RUN["run"](FIXTURE, tmp_path / "second")
    keys = ("query_id", "requested_profile", "ranked_ids", "precision", "recall", "f1", "ap", "coverage_mode")
    assert [tuple(r[k] for k in keys) for r in a] == [tuple(r[k] for k in keys) for r in b]
    assert len(a) == 21
    easy = next(r for r in a if r["query_id"] == "easy" and r["requested_profile"] == "B0")
    assert easy["ranked_ids"] == ["bird-A", "bird-H", "bird-B", "bird-C", "bird-D"]
    assert easy["precision"] == .4 and easy["recall"] == 1
    assert any(r["coverage_mode"] == "DEGRADED" for r in a)
    assert any(r["status"] == "MISSING_GROUND_TRUTH" for r in a)
    assert any(r["status"] == "UNJUDGED_HIT" for r in a)
    assert any(r["short"] for r in a)
    with (out / "failures.csv").open(encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 3
    schema = json.loads((fixture_dir / "cbir.schema.json").read_text(encoding="utf-8"))
    for row in RUN["strict_read"](out / "responses.json"):
        Draft202012Validator(schema).validate(row["response"])
    for name in ("precision", "recall", "map", "latency", "precision-by-query"):
        assert "MOCK / SYNTHETIC" in (out / f"{name}.svg").read_text(encoding="utf-8")


def test_lock_detects_relevance_edit(tmp_path):
    from shutil import copytree

    path = tmp_path / "dataset"
    copytree(FIXTURE, path)
    p = path / "relevance.json"
    p.write_text(p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="checksums"):
        RUN["load_experiment"](path)


def test_readiness_detects_multiple_contract_failures(fixture_dir):
    schema, gallery, query, spec = (
        json.loads((fixture_dir / path).read_text(encoding="utf-8")) for path in
        ("cbir.schema.json", "gallery.mock.json", "query-features.mock.json", "feature-spec.mock.json")
    )
    assert inspect_samples(schema, gallery, query, spec, fixture_dir / "media")["status"] == "CONTRACT_SAMPLE_PASS"
    bad = deepcopy(gallery)
    bad["records"].append(deepcopy(bad["records"][0]))
    bad["records"][0]["groups"]["hsv"]["values"] = [1,1]
    bad["records"][1]["groups"]["hsv"]["values"] = [1]
    bad["records"][2]["image_uri"] = "mock://media/../bad.png"
    bad["records"][3]["feature_version"] = "mock-old"
    bad["records"][4]["groups"]["hsv"]["values"] = [float("inf"),0]
    mismatched = deepcopy(spec)
    mismatched["groups"]["hsv"]["component_order"].reverse()
    result = inspect_samples(schema, bad, query, mismatched, fixture_dir / "media")
    assert result["status"] == "CONTRACT_SAMPLE_FAIL"
    assert {i["code"] for i in result["issues"]} >= {
        "SPEC_MISMATCH","DUPLICATE_ID","INVALID_HISTOGRAM","DIMENSION_MISMATCH",
        "NON_FINITE","MEDIA_NOT_RESOLVED","VERSION_MISMATCH",
    }
    bad["records"][0]["groups"]["hsv"]["values"] = ["not numeric",0]
    assert inspect_samples(schema,bad,query,spec,fixture_dir / "media")["issues"][0]["code"] == "SCHEMA_INVALID"
