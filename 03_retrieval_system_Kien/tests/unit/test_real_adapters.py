from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from bird_cbir.adapters.callable_extractor import CallableExtractor
from bird_cbir.fusion import load_profiles
from bird_cbir.models import Problem, Upload
from bird_cbir.query import prepare
from bird_cbir.real_runtime import POLICIES, check_approval, parse_extractor_spec, strict_json
from bird_cbir.search import SearchEngine
from bird_cbir.validators import validate_bundle


ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "tests/fixtures/mock-v2"
PAYLOAD = b"\xff\xd8test payload"


def feature_spec():
    return parse_extractor_spec(strict_json(INPUTS / "extractor-candidate.json"))


def test_real_is_closed_to_unapproved_ports():
    engine = SearchEngine(mode="REAL", decoder=object(), repository=object(), extractor=object())
    result = engine.search(Upload("test.jpg", None, PAYLOAD), "B0_V2")
    assert (result.mode, result.code) == ("REAL", "INTEGRATION_REQUIRED")
    with pytest.raises(ValueError, match="approved"):
        SearchEngine(mode="REAL", approved_real=object())


def test_receipt_requires_review_and_matching_pins():
    hashes = {"sqlite": "d" * 64}
    draft = {"status": "PENDING_REVIEW", "approved_by": None, "decision_ref": None,
             "policies": POLICIES, "sha256": hashes}
    with pytest.raises(ValueError, match="approval"):
        check_approval(draft, hashes)
    signed_fixture = dict(draft, status="APPROVED", approved_by="fixture", decision_ref="unit test")
    check_approval(signed_fixture, hashes)
    with pytest.raises(ValueError, match="approval"):
        check_approval(signed_fixture, {"sqlite": "e" * 64})
    with pytest.raises(ValueError, match="approval"):
        check_approval(dict(signed_fixture, policies={}), hashes)


def test_real_profiles_are_explicit_and_not_mock():
    proposed = ROOT / "config/profiles.real.proposed.json"
    profile = load_profiles(proposed, mode="REAL")
    assert tuple(profile.profiles) == ("B0_V2", "FUSION4_GLCM_V2")
    assert profile.feature_version == feature_spec().feature_version
    with pytest.raises(ValueError):
        load_profiles(proposed)
    with pytest.raises(ValueError):
        load_profiles(ROOT / "config/profiles.mock-v2.json", mode="REAL")


def test_decoder_port_shares_original_bytes_once_and_keeps_trace_identity():
    spec = feature_spec()
    calls = []
    meta = dict(sha256=sha256(PAYLOAD).hexdigest(), feature_version=spec.feature_version,
                status="OK", reason=None, decoded_shape=[48, 32, 3], seg_method="ELLIPSE",
                exif_orientation=6, quality_flags=["ELLIPSE_FALLBACK"])

    def extract(payload):
        calls.append(payload)
        return SimpleNamespace(metadata=meta, ok=True,
                               vectors=((1.0,) + (0.0,) * 127, (1.0,) + (0.0,) * 58,
                                        (0.0,) * 7, (0.0, 0.0, 1.0, 1.0, 1.0, 1.0)))

    adapter = CallableExtractor(extract, spec)
    upload = Upload("test.jpg", None, PAYLOAD, "source-123")
    prepared = prepare(upload, adapter, query_id="test-query", mode="REAL")
    response = adapter.extract(prepared, spec)
    assert calls == [PAYLOAD]
    assert prepared.original_width == 32 and prepared.original_height == 48
    assert response.query_id == "test-query" and response.source_image_id == "source-123"
    assert response.content_sha256 == meta["sha256"] and response.image_uri.startswith("real://upload/")
    assert response.metadata["quality_flags"] == ("ELLIPSE_FALLBACK",)
    assert not isinstance(validate_bundle(response, spec, mode="REAL"), Problem)


@pytest.mark.parametrize(("reason", "code"), [
    ("MASK_EMPTY", "EXTRACTION_FAILED"), ("DECODE_FAILED", "INVALID_IMAGE"),
    ("UNSUPPORTED_IMAGE", "UNSUPPORTED_IMAGE"), ("FEATURE_INVALID", "EXTRACTION_FAILED"),
])
def test_adapter_maps_failures_without_vectors(reason, code):
    spec = feature_spec()
    meta = dict(sha256=sha256(PAYLOAD).hexdigest(), feature_version=spec.feature_version,
                reason=reason, status="INVALID")
    result = CallableExtractor(lambda data: SimpleNamespace(ok=False, metadata=meta), spec).decode(PAYLOAD)
    assert (result.mode, result.contract_version, result.code, result.details["reason"]) == ("REAL", 2, code, reason)
