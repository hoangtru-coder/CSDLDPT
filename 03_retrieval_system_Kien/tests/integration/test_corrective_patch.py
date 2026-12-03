from dataclasses import replace
from hashlib import sha256
import json
from shutil import copytree

from jsonschema import Draft202012Validator
import pytest

from bird_cbir.adapters.mock import MockExtractor, MockRepository
from bird_cbir.models import FeatureValue, GallerySnapshot, Problem, QueryInput, QueryTrace, to_contract
from bird_cbir.validators import compare_group, validate_bundle


def schema_validator(fixture_dir):
    return Draft202012Validator(json.loads((fixture_dir / "cbir.schema.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("scenario", [
    "valid", "missing-middle", "multiple-missing", "wrong-type", "null", "empty",
    "missing-id", "duplicate", "unreadable", "all-invalid", "snapshot-and-record", "bad-first", "bad-last",
])
def test_record_isolation(fixture_dir, tmp_path, scenario):
    directory = tmp_path / "fixtures"
    copytree(fixture_dir, directory)
    path = directory / "gallery.mock.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    originals = list(data["records"])
    broken = {**originals[0], "image_id": "broken"}
    del broken["groups"]
    good_ids = [row["image_id"] for row in originals]
    broken_ids = ["broken"]
    if scenario == "valid":
        broken_ids = []
    elif scenario == "all-invalid":
        good_ids = []
        data["records"] = [broken]
    else:
        data["records"].insert({"bad-first": 0, "bad-last": len(originals)}.get(scenario, 2), broken)
    if scenario == "multiple-missing":
        data["records"].insert(5, {**broken, "image_id": "broken-2"})
        broken_ids.append("broken-2")
    if scenario in {"wrong-type", "null", "empty"}:
        broken["groups"] = {"wrong-type": [], "null": None, "empty": {}}[scenario]
    if scenario == "missing-id":
        broken["groups"] = originals[0]["groups"]
        del broken["image_id"]
        broken_ids = [None]
    if scenario == "duplicate":
        broken["image_id"] = originals[0]["image_id"]
    if scenario == "snapshot-and-record":
        data["snapshot_id"] = None
    path.write_text(json.dumps(data), encoding="utf-8")
    if scenario == "unreadable":
        path.unlink()
    result = MockRepository.from_directory(directory)
    if isinstance(result, MockRepository):
        result = result.open_snapshot("mock-v1")
    if scenario in {"duplicate", "unreadable", "snapshot-and-record"}:
        assert result.code == ("REPOSITORY_UNAVAILABLE" if scenario == "unreadable" else "SNAPSHOT_INVALID")
        if scenario == "duplicate":
            assert result.details["reason"] == "DUPLICATE_ID"
        return
    assert isinstance(result, GallerySnapshot)
    actual_good = []
    actual_bad = []
    for record in result.records:
        checked = validate_bundle(record, result.spec)
        if isinstance(checked, Problem):
            assert checked.code == "INVALID_RECORD"
            schema_validator(fixture_dir).validate(to_contract(checked))
            actual_bad.append(record.image_id)
        else:
            actual_good.append(record.image_id)
    assert actual_good == good_ids and actual_bad == broken_ids
    assert len(result.records) == len(good_ids) + len(broken_ids)


def test_problem_contract_and_emitted_codes(fixture_dir, snapshot):
    from ast import Call, Constant, Name, parse
    import ast
    from pathlib import Path
    from jsonschema import ValidationError
    import bird_cbir

    validator = schema_validator(fixture_dir)
    code_enum = set(validator.schema["$defs"]["Problem"]["properties"]["code"]["enum"])
    emitted = set()
    for path in Path(bird_cbir.__file__).parent.rglob("*.py"):
        for node in ast.walk(parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, Call) and isinstance(node.func, Name) and node.func.id == "Problem":
                code = node.args[1]
                if isinstance(code, Constant):
                    emitted.add(code.value)
                else:
                    assert isinstance(code, Name) and code.id == "issue"
                    # Only this guarded version-mismatch spec branch passes a variable.
                    assert path.name == "mock.py"
                    emitted.add("VERSION_MISMATCH")
    assert emitted <= code_enum
    for code in emitted:
        payload = json.loads(json.dumps(to_contract(Problem("MOCK", code, "SYNTHETIC")), allow_nan=False))
        validator.validate(payload)
    with pytest.raises(ValidationError):
        validator.validate(to_contract(Problem("MOCK", "UNSUPPORTED_CODE", "SYNTHETIC")))
    record = snapshot.records[0]
    for bad in (replace(record, image_uri=None), replace(record, metadata=None), replace(record, groups=[])):
        problem = validate_bundle(bad, snapshot.spec)
        assert problem.code == "INVALID_RECORD"
        validator.validate(to_contract(problem))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_trace_projection_keeps_score_and_raw(fixture_dir, snapshot, bad):
    record = next(row for row in snapshot.records if row.image_id == "bird-B")
    raw = (fixture_dir / "media/query.png").read_bytes()
    upload = QueryInput(query_id="q", image_uri="mock://upload/query", content_sha256=sha256(raw).hexdigest(),
                        original_format="PNG", original_width=256, original_height=256, raw_bytes=raw)
    query = MockExtractor.from_directory(fixture_dir).extract(upload, snapshot.spec)
    group = FeatureValue("OK", [bad, 0])
    left, right = (validate_bundle(replace(item, groups={**item.groups, "lbp": group}), snapshot.spec)
                   for item in (query, record))
    assert left.raw.groups["lbp"] is group and right.raw.groups["lbp"] is group
    hsv = compare_group(left, right, "hsv")
    assert hsv.score == 0.875
    active_invalid = compare_group(left, right, "lbp")
    assert active_invalid.score is None and active_invalid.error == "ACTIVE_FEATURE_UNAVAILABLE"
    fixture = json.loads((fixture_dir / "search-result.baseline.mock.json").read_text(encoding="utf-8"))
    candidate = next(row for row in fixture["trace"]["candidates"] if row["reference"]["image_id"] == "bird-B")
    candidate["reference"] = right.for_trace()
    trace = QueryTrace(left.for_trace(), (candidate,), None)
    payload = json.loads(json.dumps(to_contract(trace), allow_nan=False))
    schema_validator(fixture_dir).validate(payload)
    for exported in (payload["query"], payload["candidates"][0]["reference"]):
        assert exported["groups"]["lbp"] == {"state": "INVALID", "values": None, "reason": "NON_FINITE"}
        assert exported["groups"]["hsv"]["state"] == "OK"


@pytest.mark.parametrize("value", ["", None, "UNKNOWN", 0, True, [], "mock", "real"])
def test_explicit_invalid_mode_is_rejected(snapshot, value):
    with pytest.raises(ValueError, match="mode"):
        validate_bundle(snapshot.records[0], snapshot.spec, mode=value)


def test_runtime_mode_and_real_adapter_status(fixture_dir, snapshot):
    from bird_cbir.validators import check_runtime_mode

    assert check_runtime_mode("MOCK") is None
    assert validate_bundle(snapshot.records[0], snapshot.spec, mode="MOCK").mode == "MOCK"
    real = check_runtime_mode("REAL")
    assert (real.mode, real.code) == ("REAL", "INTEGRATION_REQUIRED")
    schema_validator(fixture_dir).validate(to_contract(real))
    mismatch = validate_bundle(snapshot.records[0], snapshot.spec, mode="REAL")
    assert (mismatch.mode, mismatch.code) == ("REAL", "VERSION_MISMATCH")
    with pytest.raises(ValueError, match="mode"):
        check_runtime_mode(None)
