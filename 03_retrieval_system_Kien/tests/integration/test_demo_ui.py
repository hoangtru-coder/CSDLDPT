from hashlib import sha256
import json
from pathlib import Path

from jsonschema import Draft202012Validator
import pytest

from bird_cbir.demo import (
    DEGRADED, FIXTURE, MISSING_MEDIA, SHORT, STANDARD, resolve_media, run_demo, strict_json,
)
from bird_cbir.models import Upload


@pytest.fixture
def sample():
    return Upload("query.png", "image/png", (FIXTURE / "media/query.png").read_bytes())


@pytest.mark.parametrize(("scenario", "profile", "ids"), [
    (STANDARD, "B0", "ABCDE"), (STANDARD, "FUSION4", "ACDEB"),
    (DEGRADED, "FUSION4", "ACDEB"), (SHORT, "B0", "CD"),
    (MISSING_MEDIA, "B0", "ABCDE"),
])
def test_demo_real_engine_and_media(sample, scenario, profile, ids):
    result, spec = run_demo("MOCK", scenario, sample, profile)
    assert spec.feature_version == result.feature_version
    assert tuple(hit.image_id for hit in result.hits) == tuple(f"bird-{suffix}" for suffix in ids)
    assert (result.coverage_mode == "DEGRADED") == (scenario == DEGRADED)
    assert (result.status == "INSUFFICIENT_CANDIDATES") == (scenario == SHORT)
    for hit, candidate in zip(result.hits, result.trace.candidates, strict=True):
        assert candidate["score"] == hit.score
        data = resolve_media(hit.image_uri, sample.raw_bytes)
        if hit.image_id == "bird-A" and scenario == MISSING_MEDIA:
            assert data is None
        else:
            assert sha256(data).hexdigest() == candidate["reference"].content_sha256
    assert resolve_media(result.trace.query.image_uri, sample.raw_bytes) == sample.raw_bytes
    schema = Draft202012Validator(json.loads((FIXTURE / "cbir.schema.json").read_text(encoding="utf-8")))
    for value in (result, result.trace):
        schema.validate(json.loads(strict_json(value)))


def test_resolver_confines_bytes_to_fixture_or_matching_upload(sample):
    for uri in ("https://example.com/a", "mock://media/../query.png", "mock://media/a\\query.png",
                "mock://media/C:query.png", "mock://upload/" + "0" * 64, None):
        assert resolve_media(uri, sample.raw_bytes) is None


def test_real_and_invalid_file_are_explicit(sample):
    error, spec = run_demo("REAL", STANDARD, sample, "B0")
    assert (error.mode, error.code, spec) == ("REAL", "INTEGRATION_REQUIRED", None)
    error, _ = run_demo("MOCK", STANDARD, Upload("bad.png", "image/png", b""), "B0")
    assert (error.mode, error.code) == ("MOCK", "INVALID_IMAGE")


def test_streamlit_state_invalidates_previous_run():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    from bird_cbir import app

    ui = streamlit_testing.AppTest.from_file(str(Path(app.__file__)), default_timeout=20).run()
    assert not ui.exception
    ui.button[0].click().run()
    assert not ui.exception
    state = ui.session_state["search_run"][1]
    assert state.requested_profile == "B0" and len(state.hits) == 5
    ui.selectbox[1].select("FUSION4").run()
    assert not ui.exception and "search_run" not in ui.session_state
    ui.button[0].click().run()
    assert not ui.exception and ui.session_state["search_run"][1].requested_profile == "FUSION4"
