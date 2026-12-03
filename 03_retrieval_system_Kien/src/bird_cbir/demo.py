"""Compose MS05 demo ports and resolve only approved local media."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

from .adapters.mock import MockExtractor, MockRepository
from .models import FeatureValue, Problem, to_contract
from .query import PillowImageDecoder
from .search import SearchEngine

PROJECT = Path(__file__).resolve().parents[2]
FIXTURE = PROJECT / "tests/fixtures/mock"
PROFILE_CONFIG = PROJECT / "config/profiles.mock.json"
FIXTURE_V2 = PROJECT / "tests/fixtures/mock-v2"
PROFILE_CONFIG_V2 = PROJECT / "config/profiles.mock-v2.json"
STANDARD = "Đầy đủ"
DEGRADED = "Thiếu mốc mỏ/đầu"
SHORT = "Gallery chỉ có 3 bản ghi"
MISSING_MEDIA = "Ảnh tham chiếu không khả dụng"
SCENARIOS = (STANDARD, DEGRADED, SHORT, MISSING_MEDIA)


def resolve_media(uri: str | None, upload: bytes, *, fixture: Path = FIXTURE) -> bytes | None:
    if uri is None:
        return None
    if uri == f"mock://upload/{sha256(upload).hexdigest()}":
        return upload or None
    prefix = "mock://media/"
    if not uri.startswith(prefix):
        return None
    name = uri[len(prefix):]
    if not name or "/" in name or "\\" in name or ":" in name:
        return None
    try:
        directory = (fixture / "media").resolve()
        path = (directory / name).resolve()
        return path.read_bytes() if path.parent == directory else None
    except (OSError, ValueError):
        return None


class UnavailableMorphology:
    """Inject the approved alternate response for the same registered upload."""

    def __init__(self, extractor):
        self.extractor = extractor

    def extract(self, query, spec):
        result = self.extractor.extract(query, spec)
        if isinstance(result, Problem):
            return result
        return replace(result, groups={
            **result.groups, "morphology": FeatureValue("UNSUPPORTED", None, "LANDMARKS_UNAVAILABLE")
        })


def run_demo(mode, scenario, upload, profile, *, fixture=None):
    if fixture is None:
        fixture = FIXTURE_V2 if profile in ("B0_V2", "FUSION4_GLCM_V2") else FIXTURE
    if mode == "REAL":
        return SearchEngine(mode=mode).search(upload, profile), None

    repository = MockRepository.from_directory(fixture)
    if isinstance(repository, Problem):
        return repository, None
    extractor = MockExtractor.from_directory(fixture)
    if isinstance(extractor, Problem):
        return extractor, None
    if scenario == DEGRADED and repository.snapshot.contract_version == 1:
        extractor = UnavailableMorphology(extractor)
    snapshot = repository.snapshot
    profiles = PROFILE_CONFIG_V2 if snapshot.contract_version == 2 else PROFILE_CONFIG
    if scenario == SHORT:
        repository = MockRepository(replace(snapshot, snapshot_id="mock-gallery-short-v1",
                                            records=snapshot.records[:3]))
    if scenario == MISSING_MEDIA:
        repository = MockRepository(replace(
            snapshot, snapshot_id="mock-gallery-media-missing-v1",
            records=tuple(replace(record, image_uri="mock://media/missing-fixture.png")
                          if record.image_id == "bird-A" else record for record in snapshot.records),
        ))
    engine = SearchEngine(mode=mode, repository=repository, extractor=extractor,
                          decoder=PillowImageDecoder(), profiles_path=profiles)
    return engine.search(upload, profile), snapshot.spec


def strict_json(value) -> bytes:
    return (json.dumps(to_contract(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
