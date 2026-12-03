"""Load schema-v1 fixtures and implement both integration ports in MOCK mode."""
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType

from ..models import (
    FeatureRecord, FeatureSpec, FeatureValue, GallerySnapshot, supported_contract,
    GroupSpec, Problem, QueryFeatures, QueryInput,
)
from ..validators import nonempty_string, spec_issue, valid_sha256, validate_bundle

MOCK_VERSION = "mock-v1"


def _read_json(path: Path):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant: {value}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)


def _fields(data, model):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    fields = dict(data)
    if fields.pop("kind") != model.kind or "contract_version" not in fields:
        raise ValueError(f"Invalid {model.kind} envelope")
    return fields


def _feature_spec(data):
    fields = _fields(data, FeatureSpec)
    fields["groups"] = {name: GroupSpec(**value) for name, value in fields["groups"].items()}
    return FeatureSpec(**fields)


def _feature_bundle(data, model):
    fields = _fields(data, model)
    if model is FeatureRecord:
        # Keep readable records with missing envelope fields for validation/exclusion.
        for name in ("image_id", "image_uri", "metadata"):
            fields.setdefault(name, None)
    raw_groups = fields.get("groups")
    if model is FeatureRecord and not isinstance(raw_groups, dict):
        # Keep the row and its identity for a single record-level exclusion.
        fields["groups"] = raw_groups
        return model(**fields)
    if not isinstance(raw_groups, dict):
        raise ValueError("Expected a groups object")
    groups = {}
    for name, value in raw_groups.items():
        try:
            if not isinstance(value, dict) or set(value) != {"state", "values", "reason"}:
                raise TypeError("Invalid feature value")
            groups[name] = FeatureValue(**value)
        except TypeError:
            groups[name] = FeatureValue("INVALID", None, "INVALID_FEATURE_STATE")
    fields["groups"] = groups
    if isinstance(fields["metadata"], Mapping):
        fields["metadata"] = {**fields["metadata"], "mode": "MOCK", "synthetic": True}
    return model(**fields)


@dataclass(frozen=True)
class MockRepository:
    snapshot: GallerySnapshot

    @classmethod
    def from_directory(cls, directory: Path) -> "MockRepository | Problem":
        try:
            spec = _feature_spec(_read_json(directory / "feature-spec.mock.json"))
            fields = _fields(_read_json(directory / "gallery.mock.json"), GallerySnapshot)
            fields["spec"] = _feature_spec(fields["spec"])
            if fields["spec"] != spec:
                return Problem("MOCK", "VERSION_MISMATCH", "Hai đặc tả fixture không khớp.")
            if not isinstance(fields["records"], list):
                raise ValueError("records must be an array")
            fields["records"] = tuple(_feature_bundle(raw, FeatureRecord) for raw in fields["records"])
            return cls(GallerySnapshot(**fields))
        except OSError:
            return Problem("MOCK", "REPOSITORY_UNAVAILABLE", "Không đọc được gallery fixture.")
        except (AttributeError, KeyError, TypeError, ValueError):
            return Problem("MOCK", "SNAPSHOT_INVALID", "Gallery fixture sai định dạng.")

    def open_snapshot(self, expected_version: str) -> GallerySnapshot | Problem:
        snapshot = self.snapshot
        if not isinstance(snapshot, GallerySnapshot) or not isinstance(snapshot.spec, FeatureSpec):
            return Problem("MOCK", "SNAPSHOT_INVALID", "Snapshot MOCK sai kiểu.")
        if not isinstance(expected_version, str) or not expected_version.startswith("mock-") or snapshot.spec.feature_version != expected_version:
            return Problem("MOCK", "VERSION_MISMATCH", "Phiên bản snapshot MOCK không khớp.")
        issue = spec_issue(snapshot.spec)
        if issue == "VERSION_MISMATCH":
            return Problem("MOCK", issue, "Phiên bản hợp đồng đặc tả không khớp.")
        if (
            issue or not nonempty_string(snapshot.snapshot_id)
            or not supported_contract(snapshot.contract_version)
            or snapshot.contract_version != snapshot.spec.contract_version
        ):
            return Problem("MOCK", "SNAPSHOT_INVALID", "Snapshot MOCK sai hợp đồng.")
        # SearchEngine isolates non-record rows during its scan.
        ids = [
            record.image_id for record in snapshot.records
            if isinstance(record, FeatureRecord) and nonempty_string(record.image_id)
        ]
        if len(set(ids)) != len(ids):
            return Problem("MOCK", "SNAPSHOT_INVALID", "Snapshot MOCK có ID trùng.", details={"reason": "DUPLICATE_ID"})
        return snapshot


@dataclass(frozen=True)
class MockExtractor:
    spec: FeatureSpec
    responses: Mapping[str, QueryFeatures]

    def __post_init__(self):
        object.__setattr__(self, "responses", MappingProxyType(dict(self.responses)))

    @classmethod
    def from_directory(cls, directory: Path) -> "MockExtractor | Problem":
        try:
            spec = _feature_spec(_read_json(directory / "feature-spec.mock.json"))
            response = _feature_bundle(_read_json(directory / "query-features.mock.json"), QueryFeatures)
            if not valid_sha256(response.content_sha256):
                raise ValueError("Invalid fixture fingerprint")
            return cls(spec, {response.content_sha256: response})
        except (OSError, AttributeError, KeyError, TypeError, ValueError):
            return Problem("MOCK", "EXTRACTION_FAILED", "Không đọc được query fixture.")

    def extract(self, query: QueryInput, spec: FeatureSpec) -> QueryFeatures | Problem:
        query_id = query.query_id if nonempty_string(query.query_id) else None
        if spec != self.spec or not isinstance(spec.feature_version, str) or not spec.feature_version.startswith("mock-") or spec_issue(spec):
            return Problem("MOCK", "VERSION_MISMATCH", "Đặc tả extractor MOCK không khớp.", query_id)
        if not isinstance(query.raw_bytes, bytes) or not query.raw_bytes:
            return Problem("MOCK", "EXTRACTION_FAILED", "Thiếu bytes ảnh fixture.", query_id)
        fingerprint = sha256(query.raw_bytes).hexdigest()
        response = self.responses.get(fingerprint)
        if fingerprint != query.content_sha256 or response is None or response.content_sha256 != fingerprint:
            return Problem("MOCK", "EXTRACTION_FAILED", "Không có fixture khớp fingerprint ảnh.", query_id)
        if not isinstance(response.metadata, Mapping):
            return Problem("MOCK", "EXTRACTION_FAILED", "Metadata fixture không hợp lệ.", query_id)
        output = replace(
            response,
            query_id=query.query_id,
            image_uri=query.image_uri,
            content_sha256=query.content_sha256,
            source_image_id=query.source_image_id,
            metadata={**response.metadata, "mode": "MOCK", "synthetic": True},
        )
        checked = validate_bundle(output, spec, mode="MOCK")
        if isinstance(checked, Problem):
            if checked.code == "VERSION_MISMATCH":
                return checked
            return Problem("MOCK", "EXTRACTION_FAILED", checked.message, query_id, {"reason": checked.code})
        return output
