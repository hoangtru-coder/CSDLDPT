"""Integration and independent arithmetic controls for the provisional v2 contract."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
import json
from math import sqrt
from pathlib import Path
import runpy

from jsonschema import Draft202012Validator
import pytest

from bird_cbir.adapters.mock import MockExtractor, MockRepository
from bird_cbir.demo import FIXTURE_V2, PROFILE_CONFIG_V2, STANDARD, run_demo, strict_json
from bird_cbir.models import FeatureValue, Problem, Upload, to_contract
from bird_cbir.query import PillowImageDecoder
from bird_cbir.readiness import inspect_samples
from bird_cbir.search import SearchEngine
from bird_cbir.similarity import FeatureError, distance, prepare_glcm, to_score
from bird_cbir.validators import compare_group, validate_bundle

PROJECT = Path(__file__).parents[2]
METRIC = "glcm_weighted_l1_range"
B0 = "B0_V2"
PROFILE = "FUSION4_GLCM_V2"


def read(name, fixture=FIXTURE_V2):
    return json.loads((fixture / name).read_text(encoding="utf-8"))


@pytest.fixture
def upload_v2():
    return Upload("query.png", "image/png", (FIXTURE_V2 / "media/query.png").read_bytes())


@pytest.fixture
def v2():
    repo = MockRepository.from_directory(FIXTURE_V2)
    return repo.open_snapshot("mock-glcm-v2")


def engine(v2, extractor=None, config=PROFILE_CONFIG_V2):
    return SearchEngine(
        mode="MOCK", profiles_path=config, repository=MockRepository(v2),
        extractor=extractor or MockExtractor.from_directory(FIXTURE_V2), decoder=PillowImageDecoder(),
    )


def schema_check(result):
    validator = Draft202012Validator(read("cbir-v2.schema.json"))
    validator.validate(json.loads(strict_json(result)))


def test_glcm_fixed_range_oracle():
    a = [0, 0, 1, 1, 1, 1]
    b = [961, 31, 1/962, .5, 1/sqrt(2), -1]
    columns = prepare_glcm(a), prepare_glcm(b)
    d = distance(METRIC, *columns)
    # Two unit increases and two unit decreases, plus half-weighted ASM/Energy terms.
    expected = (4 + .5*(1-(.5-1/1024)/(1-1/1024))
                  + .5*(1-(1/sqrt(2)-1/32)/(1-1/32))) / 5
    assert d == pytest.approx(expected, abs=1e-15)
    assert to_score(METRIC, d) == pytest.approx(1-expected, abs=1e-15)
    assert distance(METRIC, *columns[::-1]) == d
    assert to_score(METRIC, distance(METRIC, columns[0], columns[0])) == 1
    assert to_score(METRIC, distance(METRIC, (1,)*6, (0,)*6)) == 0
    assert prepare_glcm([0,0,1,1,1,-1-1e-7])[-1] == 0


@pytest.mark.parametrize("raw", [
    [0]*5, [962,0,1,1,1,1], [0,0,1,1,1,-1.001],
    [0,0,1,1,1,float("nan")], [0,0,1,1,1,float("inf")], [True,0,1,1,1,1],
])
def test_glcm_rejects_invalid_vectors(raw):
    with pytest.raises(FeatureError):
        prepare_glcm(raw)


@pytest.mark.parametrize("profile", [B0, PROFILE])
def test_v2_oracle_rank_trace_and_schema(v2, upload_v2, profile):
    model = engine(v2).search(upload_v2, profile)
    schema_check(model)
    schema_check(model.trace)
    schema_check(v2)
    assert model.contract_version == 2
    assert model.counts == {"scanned":7,"scored":6,"excluded":{"SELF_MATCH":1}}
    source, refs = read("query-features.mock.json"), read("gallery.mock.json")["records"]
    # Independent using rational arithmetic and the stated theoretical ranges.
    ranges = [(F(0),F(961)),(F(0),F(31)),(F(1,962),F(1)),(F(1,1024),F(1)),(F(1,32),F(1)),(F(-1),F(1))]
    weights = [F(1),F(1),F(1),F(1,2),F(1,2),F(1)]
    def score(row):
        out = {}
        for g in ("hsv",) if profile == B0 else ("hsv","lbp","hu","glcm"):
            a, b = ([F(str(x)) for x in r["groups"][g]["values"]] for r in (source,row))
            if g in ("hsv","lbp"):
                out[g] = sum(min(x,y) for x,y in zip(a,b,strict=True))
            elif g == "hu":
                out[g] = 1 / (1+sum(abs(x-y) for x,y in zip(a,b,strict=True)))
            else:
                out[g] = 1-sum(w*abs(x-y)/(u-l) for w,x,y,(l,u) in zip(weights,a,b,ranges,strict=True))/5
        return sum(out.values())/len(out), out
    oracle = sorted(
        [(r["image_id"], *score(r)) for r in refs if r["content_sha256"] != source["content_sha256"]],
        key=lambda row: (-row[1],row[0]),
    )[:5]
    assert [h.image_id for h in model.hits] == [row[0] for row in oracle]
    for hit,candidate,(_, expected, components) in zip(model.hits,model.trace.candidates,oracle,strict=True):
        assert hit.score == pytest.approx(float(expected), abs=1e-12, rel=0)
        for key, score in components.items():
            term = candidate["group_terms"][key]
            assert term["score"] == pytest.approx(float(score), abs=1e-12)
            assert term["contribution"] == pytest.approx(float(score)/len(components), abs=1e-12)
            if key == "glcm":
                assert len(term["normalization"]["bounds"]) == 6
                assert term["distance"] == pytest.approx(float(1-score), abs=1e-12)
        if "hu" in components:
            assert candidate["group_terms"]["hu"]["query_prepared"] == source["groups"]["hu"]["values"] or (
                list(candidate["group_terms"]["hu"]["query_prepared"]) == source["groups"]["hu"]["values"])
    other = engine(replace(v2, records=tuple(reversed(v2.records)))).search(upload_v2, profile)
    assert other.hits == model.hits


def test_missing_glcm_and_v1_cross_version(v2, snapshot, upload_v2):
    original = MockExtractor.from_directory(FIXTURE_V2)
    template = next(iter(original.responses.values()))
    missing = replace(template, groups={**template.groups, "glcm": FeatureValue("MISSING", None, "TEST")})
    port = MockExtractor(v2.spec, {template.content_sha256: missing})
    err = engine(v2, port).search(upload_v2, PROFILE)
    assert err.code == "REQUIRED_FEATURE_UNAVAILABLE"
    schema_check(err)
    assert engine(v2, port).search(upload_v2, B0).coverage_mode == "REQUESTED"
    assert engine(snapshot).search(upload_v2, PROFILE).code == "VERSION_MISMATCH"
    assert validate_bundle(snapshot.records[0],v2.spec).code == "VERSION_MISMATCH"
    assert compare_group(validate_bundle(v2.records[0],v2.spec),
                         validate_bundle(snapshot.records[0],snapshot.spec),"glcm").error == "VERSION_MISMATCH"


def test_inactive_invalid_glcm_trace_is_in_json(v2, upload_v2):
    bad = replace(v2.records[0], groups={**v2.records[0].groups,
                  "glcm":FeatureValue("OK",[float("nan")]*6)})
    rows = replace(v2,records=(bad,*v2.records[1:]))
    result = engine(rows).search(upload_v2,B0)
    assert result.counts["scored"] == 6
    assert any(c["reference"].groups["glcm"].state == "INVALID" for c in result.trace.candidates)
    schema_check(result)
    fused = engine(rows).search(upload_v2,PROFILE)
    assert fused.counts["excluded"]["ACTIVE_FEATURE_UNAVAILABLE"] == 1


@pytest.mark.parametrize("issue", ["order","normalization","zero-width","boolean-weight","size","missing","version","nonfinite"])
def test_v2_readiness_rejects_incompatible_data(issue):
    schema,gallery,query,spec = [read(n) for n in (
        "cbir-v2.schema.json","gallery.mock.json","query-features.mock.json","feature-spec.mock.json"
    )]
    assert inspect_samples(schema,gallery,query,spec,FIXTURE_V2/"media",profile=PROFILE)["status"] == "CONTRACT_SAMPLE_PASS"
    if issue == "order":
        spec["groups"]["glcm"]["component_order"].reverse()
    elif issue == "normalization":
        spec["groups"]["glcm"]["definition"]["normalization"]["bounds"][0][1] = 962
    elif issue == "zero-width":
        spec["groups"]["glcm"]["definition"]["normalization"]["bounds"][0] = [0,0]
    elif issue == "boolean-weight":
        spec["groups"]["glcm"]["definition"]["normalization"]["weights"][0] = True
    elif issue == "size":
        query["groups"]["glcm"]["values"].pop()
    elif issue == "missing":
        query["groups"]["glcm"] = {"state":"MISSING","reason":"NO_GLCM","values":None}
    elif issue == "version":
        query["feature_version"] = "mock-v1"
    else:
        query["groups"]["glcm"]["values"][0] = float("inf")
    assert inspect_samples(schema,gallery,query,spec,FIXTURE_V2/"media",profile=PROFILE)["status"] == "CONTRACT_SAMPLE_FAIL"


@pytest.mark.parametrize("defect",["fallback","tau","weights","cross-name"])
def test_v2_profile_invariants(tmp_path,v2,upload_v2,defect):
    data=read(PROFILE_CONFIG_V2.name, PROFILE_CONFIG_V2.parent)
    profile=data["profiles"][1]
    if defect=="fallback":
        profile["fallback"]={"when_group":"glcm","profile_id":B0,"states":["MISSING","UNSUPPORTED"]}
    elif defect=="tau":
        profile["groups"][-1]["tau"]=1
    elif defect=="weights":
        profile["groups"][0]["weight"]=5e-324
        profile["groups"][1]["weight"]=1e308
    else:
        profile["profile_id"]="FUSION4"
    path=tmp_path/"profile.json"
    path.write_text(json.dumps(data))
    assert engine(v2,config=path).search(upload_v2,PROFILE).code=="INVALID_PROFILE"


def test_v2_ui_detail_and_stale_state():
    from streamlit.testing.v1 import AppTest
    from bird_cbir import app
    ui=AppTest.from_file(app.__file__,default_timeout=20).run()
    ui.button[0].click().run()
    assert ui.session_state["search_run"][1].contract_version == 1
    ui.radio[2].set_value("MOCK-V2").run()
    assert "search_run" not in ui.session_state
    ui.selectbox[1].select(PROFILE).run()
    ui.button[0].click().run()
    assert not ui.exception
    result=ui.session_state["search_run"][1]
    assert result.contract_version==2
    assert any(e.label=="GLCM" for e in ui.expander)
    assert not any(e.label=="Tỷ lệ mỏ/đầu" for e in ui.expander)
    assert len(ui.get("download_button"))==2


@pytest.mark.parametrize("include_trace",[False,True])
def test_v2_evaluation_uses_real_runner_and_contract(tmp_path,include_trace):
    runner=runpy.run_path(str(PROJECT/"scripts/run_evaluation.py"))
    data=PROJECT/"tests/fixtures/evaluation-v2"
    out=tmp_path/"eval"
    rows=runner["run"](data,out,include_trace=include_trace)
    assert len(rows)==8 and sum(row["failed"] for row in rows)==2
    schema=Draft202012Validator(read("cbir-v2.schema.json"))
    for item in read("responses.json",out):
        schema.validate(item["response"])


def test_glcm_zero_variance_gallery_uses_fixed_bounds(v2, upload_v2):
    constant = FeatureValue("OK", [0,0,1,1,1,-1])
    rows = tuple(replace(r, groups={**r.groups, "glcm": constant}) for r in v2.records)
    result = engine(replace(v2, records=rows)).search(upload_v2, PROFILE)
    schema_check(result)
    assert all(row["group_terms"]["glcm"]["distance"] == .2 for row in result.trace.candidates)
    assert all(row["group_terms"]["glcm"]["score"] == .8 for row in result.trace.candidates)
