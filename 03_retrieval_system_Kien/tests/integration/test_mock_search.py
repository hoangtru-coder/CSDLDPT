from dataclasses import replace
from fractions import Fraction as F
from io import BytesIO
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from PIL import Image
import pytest

from bird_cbir.adapters.mock import MockExtractor, MockRepository
from bird_cbir.models import FeatureValue, Problem, Upload, to_contract
from bird_cbir.query import PillowImageDecoder, prepare
from bird_cbir.search import SearchEngine

PROFILE = Path(__file__).parents[2] / "config/profiles.mock.json"


@pytest.fixture
def upload(fixture_dir):
    return Upload("query.png", None, (fixture_dir / "media/query.png").read_bytes())


@pytest.fixture
def rig(fixture_dir, snapshot, upload):
    extractor = MockExtractor.from_directory(fixture_dir)

    def run(profile="B0", *, records=None, query_change=None, adapter=None,
            mode="MOCK", profiles_path=PROFILE, input_upload=upload):
        repository = MockRepository(snapshot if records is None else replace(snapshot, records=records))
        ext = extractor
        if query_change is not None:
            class Modified:
                def extract(self, query, spec):
                    return query_change(extractor.extract(query, spec))
            ext = Modified()
        engine = SearchEngine(mode=mode, profiles_path=profiles_path, repository=adapter or repository,
                              extractor=ext, decoder=PillowImageDecoder())
        result = engine.search(input_upload, profile)
        schema = json.loads((fixture_dir / "cbir.schema.json").read_text(encoding="utf-8"))
        Draft202012Validator(schema).validate(json.loads(json.dumps(to_contract(result), allow_nan=False)))
        return result
    return run


@pytest.mark.parametrize(("profile", "filename"), [
    ("B0", "search-result.baseline.mock.json"),
    ("FUSION4", "search-result.mock.json"),
    ("DEGRADED", "search-result.degraded.mock.json"),
    ("FUSION3", "search-result.degraded.mock.json"),
])
def test_golden_query(rig, fixture_dir, profile, filename):
    def missing(query):
        return replace(query, groups={**query.groups, "morphology":
                       FeatureValue("UNSUPPORTED", None, expected["degradation_reason"])})
    expected = json.loads((fixture_dir / filename).read_text(encoding="utf-8"))
    result = rig("FUSION4" if profile == "DEGRADED" else profile,
                 query_change=missing if profile == "DEGRADED" else None)
    want_ids = [hit["image_id"] for hit in expected["hits"]]
    assert [hit.image_id for hit in result.hits] == want_ids
    assert list(result.active_groups) == expected["active_groups"]
    assert result.effective_profile == expected["effective_profile"]
    assert result.coverage_mode == ("DEGRADED" if profile == "DEGRADED" else "REQUESTED")
    assert result.degradation_reason == (expected["degradation_reason"] if profile == "DEGRADED" else None)
    assert result.counts == expected["counts"]
    assert result.query_id == result.trace.query.query_id and result.query_latency_ms >= 0
    for hit, observed, golden in zip(result.hits, result.trace.candidates, expected["trace"]["candidates"], strict=True):
        assert observed["rank"] == hit.rank == golden["rank"]
        assert observed["reference"].image_id == hit.image_id
        assert observed["score"] == hit.score == pytest.approx(golden["score"], abs=1e-12, rel=0)
        contributions = []
        for name, term in observed["group_terms"].items():
            assert list(observed["group_terms"]) == list(result.active_groups)
            oracle = golden["group_terms"][name]
            a, b = (tuple(F(str(x)) for x in oracle[key]) for key in ("query_prepared", "reference_prepared"))
            d = sum(abs(x - y) for x, y in zip(a, b, strict=True))
            s = 1 - d / 2 if term["tau"] is None else F(str(term["tau"])) / (F(str(term["tau"])) + d)
            assert term["distance"] == pytest.approx(float(d), abs=1e-12)
            assert term["score"] == pytest.approx(float(s), abs=1e-12)
            assert tuple(term["query_prepared"]) == tuple(oracle["query_prepared"])
            assert tuple(term["reference_prepared"]) == tuple(oracle["reference_prepared"])
            assert term["metric"] == oracle["metric"] and term["tau"] == oracle["tau"]
            assert term["normalized_weight"] == pytest.approx(1 / len(result.active_groups))
            assert term["raw_weight"] == 1
            contributions.append(term["contribution"])
        assert sum(contributions) == pytest.approx(hit.score, abs=1e-12, rel=0)


@pytest.mark.parametrize("size", [0, 1, 4, 5, 6, 1000])
def test_top_k_sizes_and_exact_tie(rig, snapshot, size):
    source = snapshot.records[0]
    records = []
    for i in range(size):
        count = (i * 17) % 17 if i < 8 else (i * 19) % 65
        p = count / 64
        records.append(replace(source, image_id=f"I{i:04d}", content_sha256=None,
                               groups={**source.groups, "hsv": FeatureValue("OK", [p, 1 - p])}))
    expected = sorted(range(size), key=lambda i: (abs(F(3, 4) - F(records[i].groups["hsv"].values[0])), f"I{i:04d}"))[:5]
    a, b = rig(records=records), rig(records=list(reversed(records)))
    assert a.counts["scanned"] == size
    assert a.hits == b.hits
    assert [hit.image_id for hit in a.hits] == [f"I{i:04d}" for i in expected]
    assert a.status == ("COMPLETE" if size >= 5 else "INSUFFICIENT_CANDIDATES")


def test_excludes_bad_rows_and_keeps_inactive_nan_inf(rig, snapshot, upload):
    row = next(item for item in snapshot.records if item.image_id == "bird-B")
    faulty = [
        replace(row, image_id="bad-map", groups=None),
        replace(row, image_id="old", feature_version="mock-old"),
        replace(row, image_id="missing", groups={**row.groups, "hsv": FeatureValue("MISSING", None, "NO_HSV")}),
    ]
    for value in (float("nan"), float("inf"), -float("inf")):
        inactive = replace(row, groups={**row.groups, "lbp": FeatureValue("OK", [value, 0])})
        records = [*snapshot.records[:2], *faulty, *snapshot.records[2:-1], inactive]
        result = rig(records=records, input_upload=replace(upload, source_image_id="bird-A"))
        assert result.counts == {"scanned": 10, "scored": 5, "excluded": {
            "INVALID_RECORD": 1, "VERSION_MISMATCH": 1, "ACTIVE_FEATURE_UNAVAILABLE": 1, "SELF_MATCH": 2,
        }}
        match = next(candidate for candidate in result.trace.candidates if candidate["reference"].image_id == "bird-B")
        assert match["reference"].groups["lbp"] == FeatureValue("INVALID", None, "NON_FINITE")
        assert set(match["group_terms"]) == {"hsv"}


@pytest.mark.parametrize(("name", "state", "code"), [
    ("morphology", "INVALID", "REQUIRED_FEATURE_UNAVAILABLE"),
    ("lbp", "MISSING", "REQUIRED_FEATURE_UNAVAILABLE"),
])
def test_no_degradation_for_wrong_missing_state(rig, name, state, code):
    result = rig("FUSION4", query_change=lambda q: replace(
        q, groups={**q.groups, name: FeatureValue(state, None, "AUDIT")}))
    assert result.code == code and result.details["group"] == name


def test_snapshot_failure_and_no_real_fallback(rig, snapshot):
    assert rig(records=[*snapshot.records, snapshot.records[0]]).code == "SNAPSHOT_INVALID"
    assert rig().status == "COMPLETE"

    class Unavailable:
        def open_snapshot(self, expected_version):
            raise OSError("offline")
    assert rig(adapter=Unavailable()).code == "REPOSITORY_UNAVAILABLE"
    real = rig(mode="REAL", adapter=Unavailable())
    assert isinstance(real, Problem) and (real.mode, real.code) == ("REAL", "INTEGRATION_REQUIRED")
    with pytest.raises(ValueError, match="mode"):
        rig(mode="")


def test_query_provenance_and_invalid_upload(rig, upload):
    assert rig(query_change=lambda q: replace(q, source_image_id="forged")).code == "EXTRACTION_FAILED"
    assert rig(query_change=lambda q: replace(q, feature_version="mock-other")).code == "VERSION_MISMATCH"
    assert rig(input_upload=replace(upload, raw_bytes=b"")).code == "INVALID_IMAGE"
    assert rig(input_upload=replace(upload, raw_bytes=b"not an image")).code == "UNSUPPORTED_IMAGE"
    assert rig(input_upload=replace(upload, raw_bytes=upload.raw_bytes[:20])).code == "INVALID_IMAGE"
    assert rig(input_upload=replace(upload, raw_bytes=b"x" * (10 * 1024 * 1024 + 1))).code == "INVALID_IMAGE"
    data = BytesIO()
    Image.new("RGB", (2, 3)).save(data, format="JPEG")
    jpeg = replace(upload, raw_bytes=data.getvalue())
    decoded = prepare(jpeg, PillowImageDecoder())
    assert (decoded.original_format, decoded.original_width, decoded.original_height) == ("JPEG", 2, 3)
    assert rig(input_upload=jpeg).code == "EXTRACTION_FAILED"
    data = BytesIO()
    Image.new("1", (5000, 4001)).save(data, format="PNG")
    assert rig(input_upload=replace(upload, raw_bytes=data.getvalue())).code == "INVALID_IMAGE"


def test_numeric_error_isolated_and_no_score_rounding(rig, snapshot):
    source = next(r for r in snapshot.records if r.image_id == "bird-B")
    overflow = replace(source, image_id="overflow", groups={**source.groups, "hu": FeatureValue("OK", [-1e308] * 7)})
    def large(q):
        return replace(q, groups={**q.groups, "hu": FeatureValue("OK", [1e308, 0, 0, 0, 0, 0, 0])})
    actual = rig("FUSION3", records=[source, overflow], query_change=large)
    assert actual.counts == {"scanned": 2, "scored": 1, "excluded": {"NUMERIC_ERROR": 1}}
    almost = replace(source, image_id="A", groups={**source.groups, "hsv": FeatureValue("OK", [0.75 - 2**-40, 0.25 + 2**-40])})
    exact = replace(source, image_id="Z", groups={**source.groups, "hsv": FeatureValue("OK", [0.75, 0.25])})
    assert [hit.image_id for hit in rig(records=[almost, exact]).hits] == ["Z", "A"]


def test_gallery_missing_active_group_does_not_degrade(rig, snapshot):
    source = next(r for r in snapshot.records if r.image_id == "bird-B")
    missing = replace(source, groups={**source.groups, "morphology": FeatureValue("MISSING", None, "NO_RATIO")})
    result = rig("FUSION4", records=[missing, snapshot.records[0]])
    assert result.coverage_mode == "REQUESTED" and len(result.active_groups) == 4
    assert result.counts["excluded"] == {"ACTIVE_FEATURE_UNAVAILABLE": 1}

def test_stream_failure_discards_partial_result(rig, snapshot):
    class StreamSnapshot(type(snapshot)):
        def __post_init__(self):
            # Simulate a port exposing the iterable permitted by the logical contract.
            pass

    def stream():
        yield snapshot.records[0]
        raise OSError("stream interrupted")

    class BrokenStream:
        def open_snapshot(self, expected_version):
            return StreamSnapshot(snapshot.snapshot_id, snapshot.spec, stream())

    response = rig(adapter=BrokenStream())
    assert isinstance(response, Problem) and response.code == "REPOSITORY_UNAVAILABLE"
