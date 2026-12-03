from dataclasses import replace
from hashlib import sha256
import json
from shutil import copytree

from jsonschema import Draft202012Validator
import pytest

from bird_cbir.adapters.mock import MockExtractor, MockRepository
from bird_cbir.models import FeatureValue, GallerySnapshot, Problem, QueryFeatures, QueryInput, to_contract
from bird_cbir.ports import FeatureExtractor, FeatureRepository
from bird_cbir.validators import SimilarityResult, compare_group, validate_bundle


@pytest.fixture
def query_input(fixture_dir):
    data = (fixture_dir / "media/query.png").read_bytes()
    return QueryInput(
        query_id="runtime-query", image_uri="mock://upload/runtime.png",
        content_sha256=sha256(data).hexdigest(), raw_bytes=data,
        original_format="PNG", original_width=256, original_height=256,
        source_image_id="trusted-source",
    )


@pytest.mark.parametrize(("name", "distance", "score", "tau"), [
    ("hsv", 0.25, 0.875, None),
    ("lbp", 0.5, 0.75, None),
    ("hu", 1, 0.5, 1),
    ("morphology", 0.25, 0.5, 0.25),
])
def test_mock_ports_to_similarity_evidence(fixture_dir, query_input, name, distance, score, tau):
    repo: FeatureRepository = MockRepository.from_directory(fixture_dir)
    snapshot = repo.open_snapshot("mock-v1")
    assert isinstance(snapshot, GallerySnapshot)
    extractor: FeatureExtractor = MockExtractor.from_directory(fixture_dir)
    query = extractor.extract(query_input, snapshot.spec)
    assert isinstance(query, QueryFeatures)
    for name_of_field in ("query_id", "image_uri", "content_sha256", "source_image_id"):
        assert getattr(query, name_of_field) == getattr(query_input, name_of_field)
    assert query.metadata["mode"] == "MOCK" and query.metadata["synthetic"] is True
    record = next(record for record in snapshot.records if record.image_id == "bird-B")
    assert record.metadata["mode"] == "MOCK"
    left, right = (validate_bundle(item, snapshot.spec) for item in (query, record))
    result = compare_group(left, right, name, tau=tau)
    assert isinstance(result, SimilarityResult)
    assert (result.validation_status, result.error, result.mode) == ("VALID", None, "MOCK")
    assert result.distance == distance and result.score == score
    assert result.tau == tau and result.feature_version == "mock-v1"
    assert result.query.raw == query.groups[name]
    assert result.reference.raw == record.groups[name]
    assert result.query.prepared is not None and result.reference.prepared is not None


def test_snapshot_and_error_outputs_conform_schema(fixture_dir, query_input):
    schema = json.loads((fixture_dir / "cbir.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    original_names = {
        "feature-record.mock.json", "feature-spec.mock.json", "gallery.mock.json",
        "problem.real.example.json", "profiles.mock.json", "query-features.mock.json",
        "search-result.baseline.mock.json", "search-result.degraded.mock.json",
        "search-result.mock.json",
    }
    for name in original_names:
        validator.validate(json.loads((fixture_dir / name).read_text()))
    repo = MockRepository.from_directory(fixture_dir)
    snapshot = repo.open_snapshot("mock-v1")
    extractor = MockExtractor.from_directory(fixture_dir)
    for item in (
        snapshot, snapshot.records[0], snapshot.spec,
        repo.open_snapshot("different-v1"),
        extractor.extract(query_input, snapshot.spec),
        extractor.extract(replace(query_input, raw_bytes=b"unknown"), snapshot.spec),
    ):
        validator.validate(json.loads(json.dumps(to_contract(item), allow_nan=False)))


def test_snapshot_data_is_immutable(snapshot):
    with pytest.raises(TypeError):
        snapshot.spec.preprocessing["fixture"] = False
    with pytest.raises(TypeError):
        snapshot.records[0].groups["hsv"] = None
    with pytest.raises(TypeError):
        snapshot.records[0].metadata["morphology"]["head_length"] = 999
    assert isinstance(snapshot.records[0].groups["hsv"].values, tuple)


def test_repository_empty_and_malformed_groups(snapshot):
    assert MockRepository(replace(snapshot, records=[])).open_snapshot("mock-v1").records == ()
    record = snapshot.records[0]
    cases = [
        ("hsv", FeatureValue("OK", [1]), "DIMENSION_MISMATCH"),
        ("hsv", FeatureValue("OK", [float("nan"), 0]), "NON_FINITE"),
        ("lbp", FeatureValue("OK", [float("inf"), 0]), "NON_FINITE"),
        ("morphology", FeatureValue("MISSING", None, "OCCLUDED"), "OCCLUDED"),
    ]
    for group, value, reason in cases:
        bad = replace(record, groups={**record.groups, group: value})
        snapshot_with_error = MockRepository(replace(snapshot, records=[bad])).open_snapshot("mock-v1")
        assert validate_bundle(snapshot_with_error.records[0], snapshot.spec).groups[group].reason == reason


def test_repository_expected_and_record_version_policies(snapshot):
    assert MockRepository(snapshot).open_snapshot("mock-v2").code == "VERSION_MISMATCH"
    older = replace(snapshot.records[0], feature_version="mock-old")
    loaded = MockRepository(replace(snapshot, records=[older])).open_snapshot("mock-v1")
    assert loaded.records[0] == older
    assert validate_bundle(loaded.records[0], loaded.spec).code == "VERSION_MISMATCH"


def test_repository_duplicate_rejects_entire_snapshot(snapshot):
    duplicated = replace(snapshot, records=[*snapshot.records, snapshot.records[0]])
    outcome = MockRepository(duplicated).open_snapshot("mock-v1")
    assert isinstance(outcome, Problem)
    assert outcome.code == "SNAPSHOT_INVALID" and outcome.details["reason"] == "DUPLICATE_ID"


@pytest.mark.parametrize(("change", "code"), [
    (None, "REPOSITORY_UNAVAILABLE"),
    ('{"kind": "GallerySnapshot", "records": [NaN]}', "SNAPSHOT_INVALID"),
    ('{"kind": "GallerySnapshot", "records": [Infinity]}', "SNAPSHOT_INVALID"),
    ("broken-tail", "SNAPSHOT_INVALID"),
])
def test_repository_load_failure_is_atomic(fixture_dir, tmp_path, change, code):
    directory = tmp_path / "mock"
    copytree(fixture_dir, directory)
    repository = MockRepository.from_directory(directory)
    first = repository.open_snapshot("mock-v1")
    path = directory / "gallery.mock.json"
    if change is None:
        path.unlink()
    elif change == "broken-tail":
        path.write_text(path.read_text(encoding="utf-8") + "%", encoding="utf-8")
    else:
        path.write_text(change, encoding="utf-8")
    failure = MockRepository.from_directory(directory)
    assert isinstance(failure, Problem) and failure.code == code
    assert repository.open_snapshot("mock-v1") is first


def test_extractor_unknown_and_forged_fingerprints(fixture_dir, snapshot, query_input):
    extractor = MockExtractor.from_directory(fixture_dir)
    for data in (
        replace(query_input, raw_bytes=b"unknown"),
        replace(query_input, content_sha256="0" * 64),
        replace(query_input, raw_bytes=b"unknown", content_sha256=sha256(b"unknown").hexdigest()),
    ):
        result = extractor.extract(data, snapshot.spec)
        assert isinstance(result, Problem)
        assert (result.code, result.mode, result.query_id) == ("EXTRACTION_FAILED", "MOCK", query_input.query_id)


def test_extractor_requires_same_spec(fixture_dir, snapshot, query_input):
    extractor = MockExtractor.from_directory(fixture_dir)
    spec = snapshot.spec
    mismatch = replace(spec.groups["hu"], encoding="hu_raw")
    for incompatible in (
        replace(spec, feature_version="real-v1"),
        replace(spec, groups={**spec.groups, "hu": mismatch}),
    ):
        assert extractor.extract(query_input, incompatible).code == "VERSION_MISMATCH"


def test_degraded_query_is_explicitly_injected(fixture_dir, snapshot, query_input):
    default = MockExtractor.from_directory(fixture_dir)
    payload = json.loads((fixture_dir / "search-result.degraded.mock.json").read_text())
    missing = payload["trace"]["query"]["groups"]["morphology"]
    original = default.responses[query_input.content_sha256]
    override = replace(original, groups={**original.groups, "morphology": FeatureValue(**missing)})
    injected = MockExtractor(snapshot.spec, {query_input.content_sha256: override})
    ordinary = default.extract(query_input, snapshot.spec)
    degraded = injected.extract(query_input, snapshot.spec)
    assert ordinary.groups["morphology"].state == "OK"
    group = validate_bundle(degraded, snapshot.spec).groups["morphology"]
    assert group.state == "UNSUPPORTED" and group.prepared is None and group.reason == missing["reason"]


def test_readable_record_missing_uri_is_left_for_exclusion(fixture_dir, tmp_path):
    directory = tmp_path / "mock"
    copytree(fixture_dir, directory)
    path = directory / "gallery.mock.json"
    gallery = json.loads(path.read_text(encoding="utf-8"))
    del gallery["records"][0]["image_uri"]
    path.write_text(json.dumps(gallery), encoding="utf-8")
    snapshot = MockRepository.from_directory(directory).open_snapshot("mock-v1")
    assert len(snapshot.records) == len(gallery["records"])
    assert validate_bundle(snapshot.records[0], snapshot.spec).code == "INVALID_RECORD"


def test_search_result_and_trace_model_conform_schema(fixture_dir, snapshot, query_input):
    from bird_cbir.models import QueryTrace, RankedHit, SearchResult

    data = json.loads((fixture_dir / "search-result.baseline.mock.json").read_text())
    raw_trace = data.pop("trace")
    query = MockExtractor.from_directory(fixture_dir).extract(query_input, snapshot.spec)
    trace = QueryTrace(query, raw_trace["candidates"], raw_trace["timings_ms"])
    hits = tuple(RankedHit(**hit) for hit in data.pop("hits"))
    data.pop("kind")
    data["query_id"] = query.query_id
    result = SearchResult(**data, hits=hits, trace=trace)
    schema = json.loads((fixture_dir / "cbir.schema.json").read_text())
    Draft202012Validator(schema).validate(to_contract(result))
