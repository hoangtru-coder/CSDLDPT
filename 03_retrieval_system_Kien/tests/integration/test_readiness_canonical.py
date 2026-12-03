"""Reproduce QA07B-01 and QA07B-02 against real CLI/validator entry points."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from bird_cbir.readiness import _spec, inspect_samples
from bird_cbir.validators import spec_issue

PROJECT = Path(__file__).parents[2]


def fixtures(version):
    folder = PROJECT / "tests/fixtures" / ("mock-v2" if version == 2 else "mock")
    schema = "cbir-v2.schema.json" if version == 2 else "cbir.schema.json"
    names = (schema, "gallery.mock.json", "query-features.mock.json", "feature-spec.mock.json")
    return folder, [json.loads((folder / name).read_text(encoding="utf8")) for name in names]


@pytest.mark.parametrize(("version","profile","expected"), [
    (2,"FUSION4","VERSION_MISMATCH"), (1,"FUSION4_GLCM_V2","VERSION_MISMATCH"),
    (2,"B0","VERSION_MISMATCH"), (1,"B0_V2","VERSION_MISMATCH"),
    (2,"unknown","INVALID_PROFILE"), (1,"FUSION4",None), (2,"FUSION4_GLCM_V2",None),
])
def test_qa07b_01_profiles_and_cli(version,profile,expected):
    folder, data = fixtures(version)
    result = inspect_samples(*data,folder/"media",profile=profile)
    if expected:
        assert result["status"]=="CONTRACT_SAMPLE_FAIL"
        assert ("profile",expected) in {(i["scope"],i["code"]) for i in result["issues"]}
        assert result["effective_profile"] is None
        assert result["active_groups"] == []
        assert result["same_image_parity"]["status"] == "UNVERIFIED"
    else:
        assert result["status"] == "CONTRACT_SAMPLE_PASS"
    config = "cbir-v2.schema.json" if version == 2 else "cbir.schema.json"
    proc = subprocess.run(
        [sys.executable,str(PROJECT/"scripts/check_readiness.py"),
         "--schema",str(folder/config),"--gallery",str(folder/"gallery.mock.json"),
         "--query",str(folder/"query-features.mock.json"),"--extractor-spec",str(folder/"feature-spec.mock.json"),
         "--media-root",str(folder/"media"),"--profile",profile], cwd=PROJECT,
        encoding="utf8",env={**__import__("os").environ,"PYTHONIOENCODING":"utf-8"},
        capture_output=True,check=False)
    assert proc.returncode == int(expected is not None)
    assert not proc.stderr
    assert json.loads(proc.stdout) == result


@pytest.mark.parametrize(("field","value","code"), [
    ("contract_version",3,"SCHEMA_INVALID"), ("feature_version","mock-wrong","VERSION_MISMATCH"),
])
def test_qa07b_01_incompatible_envelopes(field,value,code):
    folder,[schema,gallery,query,extractor] = fixtures(2)
    query[field] = value
    result = inspect_samples(schema,gallery,query,extractor,folder/"media",profile="B0_V2")
    assert result["status"] == "CONTRACT_SAMPLE_FAIL"
    assert code in {item["code"] for item in result["issues"]}


@pytest.mark.parametrize(("group","side","mutation"),[
    ("hsv","neither","valid"),
    ("hsv","gallery","swap"),("lbp","extractor","swap"),
    ("hsv","both","swap"),("lbp","both","swap"),
    ("hsv","both","different"),("hsv","both","absent"),
    ("hsv","both","duplicate"),("lbp","both","short"),
    ("hsv","both","mapping"),("lbp","both","mapping"),
    ("hu","both","swap"),("glcm","both","swap"),
])
def test_qa07b_02_independent_canonical_check(group,side,mutation):
    folder,[schema,gallery,query,extractor] = fixtures(2)
    for i, (name,spec) in enumerate((("gallery",gallery["spec"]),("extractor_spec",extractor))):
        if side not in (name, "extractor" if name=="extractor_spec" else name, "both"):
            continue
        entry = spec["groups"][group]
        order = entry["component_order"]
        if mutation in ("swap","different"):
            index = 1+i if mutation == "different" else 1
            order[0],order[index] = order[index],order[0]
        elif mutation == "absent":
            del entry["component_order"]
        elif mutation == "duplicate":
            order[1] = order[0]
        elif mutation == "short":
            order.pop()
            entry["dimension"] -= 1
        elif mutation == "mapping":
            entry["definition"]["bin_mapping"] = [1,0]
    result = inspect_samples(schema,gallery,query,extractor,folder/"media",profile="FUSION4_GLCM_V2")
    assert result["status"] == ("CONTRACT_SAMPLE_PASS" if mutation == "valid" else "CONTRACT_SAMPLE_FAIL")
    if mutation in ("swap","different","mapping") and group in ("hsv","lbp"):
        scopes = {issue["scope"] for issue in result["issues"] if issue["code"].startswith("CANONICAL_")}
        expected = {"gallery","extractor_spec"} if side=="both" else {"gallery" if side=="gallery" else "extractor_spec"}
        assert scopes == expected
        for name,payload in (("gallery",gallery["spec"]),("extractor_spec",extractor)):
            assert (spec_issue(_spec(payload)) == "INVALID_SPEC") == (name in expected)


def test_unregistered_feature_version_never_claims_canonical_pass():
    folder,[schema,gallery,query,extractor] = fixtures(2)
    for value in (gallery["spec"],query,extractor,*gallery["records"]):
        value["feature_version"]="mock-glcm-v2-unregistered"
    result=inspect_samples(schema,gallery,query,extractor,folder/"media",profile="FUSION4_GLCM_V2")
    assert result["status"]=="CONTRACT_SAMPLE_UNVERIFIED"
    assert result["canonical_spec"]["status"]=="UNVERIFIED"
