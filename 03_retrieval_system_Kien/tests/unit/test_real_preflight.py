from hashlib import sha256
from io import BytesIO
from pathlib import Path
from struct import pack
from types import SimpleNamespace

import pytest
from PIL import Image

from bird_cbir.adapters.sqlite_gallery import decode_vector
from bird_cbir.models import FeatureRecord, GallerySnapshot, Problem, Upload
from bird_cbir.real_inputs import _check_image, media_path
from bird_cbir.real_trace import describe_real_response


def test_persisted_float32_is_checked():
    assert decode_vector(pack("<2f", 0.25, 0.75), 2) == (0.25, 0.75)
    with pytest.raises(ValueError, match="kích thước"):
        decode_vector(pack("<f", 0.5), 2)
    with pytest.raises(ValueError, match="hữu hạn"):
        decode_vector(pack("<f", float("nan")), 1)


@pytest.mark.parametrize("locator", ("../outside.jpg", "C:other.jpg", "."))
def test_media_root_rejects_invalid_relative_paths(locator):
    with pytest.raises(ValueError, match="media root"):
        media_path(Path.cwd().resolve(), locator)


def test_input_hash_failure_is_identified_before_decode(monkeypatch):
    import bird_cbir.real_inputs as inputs

    # Patch the file lookup only. Decoding an invalid enrollment must never be attempted.
    path = Path(__file__)
    monkeypatch.setattr(inputs, "media_path", lambda *_: path)
    decoder = SimpleNamespace(decode=lambda _: pytest.fail("decoded unverified bytes"))
    assert _check_image(path.parent, {"image_path": "input.jpg", "processed_sha256": "0" * 64}, decoder) == (
        "MEDIA_HASH_MISMATCH"
    )


def test_real_problem_keeps_ms06_ground_truth_and_blocks_configuration_failures():
    data = BytesIO()
    Image.new("RGB", (8, 8)).save(data, format="JPEG")
    upload = Upload("independent.jpg", "image/jpeg", data.getvalue())
    digest = sha256(upload.raw_bytes).hexdigest()
    spec = SimpleNamespace(feature_version="test-contract")
    records = tuple(
        FeatureRecord(image_id=ident, image_uri=f"{ident}.jpg", content_sha256=checksum,
                      species_label="1", metadata={}, feature_version=spec.feature_version,
                      groups={}, contract_version=2)
        for ident, checksum in [("shared", digest), ("eligible", "1" * 64)]
    )
    snapshot = GallerySnapshot("test-snapshot", spec, records, contract_version=2)
    arguments = dict(upload=upload, enrolled_id="q", cohort="same_species_proxy", snapshot=snapshot,
                     judgment={"labels": {"eligible": 1, "shared": 1}, "complete": True})
    failure = Problem("REAL", "EXTRACTION_FAILED", "test branch", "search-q", contract_version=2)
    row, trace = describe_real_response(failure, 3, "B0_V2", **arguments)
    assert row["failed"] and row["eligible"] == row["relevant_total"] == 1
    assert row["precision"] == row["recall"] == row["f1"] == row["ap"] == 0
    assert trace["query_sha256"] == digest and trace["response"]["query_id"] == "search-q"
    arguments["judgment"] = {"labels": None, "complete": False}
    row, _ = describe_real_response(failure, 3, "B0_V2", **arguments)
    assert row["precision"] is None
    with pytest.raises(ValueError, match="INTEGRATION_REQUIRED"):
        describe_real_response(Problem("REAL", "INTEGRATION_REQUIRED", "", contract_version=2),
                               3, "B0_V2", **arguments)
