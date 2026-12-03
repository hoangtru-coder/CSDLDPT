"""Contract v1 data and immutable snapshots."""
from dataclasses import dataclass, field, fields, is_dataclass
from enum import StrEnum
from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar, Literal

CONTRACT_VERSION = 1
Vector = tuple[float, ...]
Group = Literal["hsv", "lbp", "hu", "morphology", "glcm"]
Mode = Literal["MOCK", "REAL"]
MetricId = Literal["hist_l1", "hu_l1", "ratio_abs", "glcm_weighted_l1_range"]
GROUPS = ("hsv", "lbp", "hu", "morphology")
GROUPS_V2 = ("hsv", "lbp", "hu", "glcm")
GROUPS_BY_VERSION = MappingProxyType({1: GROUPS, 2: GROUPS_V2})


def supported_contract(version: object) -> bool:
    return type(version) is int and version in GROUPS_BY_VERSION


class FeatureState(StrEnum):
    OK = "OK"
    MISSING = "MISSING"
    INVALID = "INVALID"
    UNSUPPORTED = "UNSUPPORTED"


def _freeze(value):
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def to_contract(value):
    """Convert a contract model and its nested fields into JSON-ready containers."""
    if isinstance(value, StrEnum):
        return str(value)
    if is_dataclass(value):
        result = {item.name: to_contract(getattr(value, item.name)) for item in fields(value)}
        kind = getattr(value, "kind", None)
        if kind is not None:
            result["kind"] = kind
        return result
    if isinstance(value, Mapping):
        return {name: to_contract(item) for name, item in value.items()}
    if isinstance(value, tuple):
        return [to_contract(item) for item in value]
    return value


@dataclass(frozen=True)
class FeatureValue:
    state: FeatureState
    values: Vector | None
    reason: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "values", _freeze(self.values))


@dataclass(frozen=True)
class GroupSpec:
    dimension: int
    encoding: str
    component_order: tuple[str, ...]
    definition: Mapping[str, object]

    def __post_init__(self):
        object.__setattr__(self, "component_order", _freeze(self.component_order))
        object.__setattr__(self, "definition", _freeze(self.definition))


@dataclass(frozen=True, kw_only=True)
class FeatureSpec:
    kind: ClassVar[str] = "FeatureSpec"
    feature_version: str
    preprocessing: Mapping[str, object]
    groups: Mapping[Group, GroupSpec]
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self):
        object.__setattr__(self, "groups", _freeze(self.groups))
        object.__setattr__(self, "preprocessing", _freeze(self.preprocessing))


@dataclass(frozen=True, kw_only=True)
class FeatureBundle:
    feature_version: str
    groups: Mapping[Group, FeatureValue]
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self):
        object.__setattr__(self, "groups", _freeze(self.groups))
        if hasattr(self, "metadata"):
            object.__setattr__(self, "metadata", _freeze(self.metadata))


@dataclass(frozen=True, kw_only=True)
class FeatureRecord(FeatureBundle):
    kind: ClassVar[str] = "FeatureRecord"
    image_id: str
    species_label: str | None
    image_uri: str
    content_sha256: str | None
    metadata: Mapping[str, object]


@dataclass(frozen=True, kw_only=True)
class QueryFeatures(FeatureBundle):
    kind: ClassVar[str] = "QueryFeatures"
    query_id: str
    source_image_id: str | None
    image_uri: str
    content_sha256: str | None
    preprocessed_uri: str | None
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class GallerySnapshot:
    kind: ClassVar[str] = "GallerySnapshot"
    snapshot_id: str
    spec: FeatureSpec
    records: tuple[FeatureRecord, ...]
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self):
        object.__setattr__(self, "records", tuple(self.records))


@dataclass(frozen=True)
class Upload:
    filename: str
    media_type_hint: str | None
    raw_bytes: bytes
    source_image_id: str | None = None


@dataclass(frozen=True)
class DecodedImage:
    image: object
    original_format: str
    width: int
    height: int


@dataclass(frozen=True, kw_only=True)
class QueryInput:
    query_id: str
    image_uri: str
    content_sha256: str
    original_format: str
    original_width: int
    original_height: int
    raw_bytes: bytes
    decoded_image: DecodedImage | None = None
    source_image_id: str | None = None


@dataclass(frozen=True)
class Problem:
    kind: ClassVar[str] = "Problem"
    mode: Mode
    code: str
    message: str
    query_id: str | None = None
    details: Mapping[str, object] = field(default_factory=dict)
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self):
        object.__setattr__(self, "details", _freeze(self.details))


@dataclass(frozen=True)
class RankedHit:
    rank: int
    image_id: str
    image_uri: str
    score: float


@dataclass(frozen=True)
class QueryTrace:
    kind: ClassVar[str] = "QueryTrace"
    query: QueryFeatures
    candidates: tuple[Mapping[str, object], ...]
    timings_ms: Mapping[str, float] | None

    def __post_init__(self):
        object.__setattr__(self, "candidates", _freeze(self.candidates))
        object.__setattr__(self, "timings_ms", _freeze(self.timings_ms))


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    kind: ClassVar[str] = "SearchResult"
    mode: Mode
    query_id: str
    snapshot_id: str
    feature_version: str
    requested_profile: str
    effective_profile: str
    coverage_mode: str
    degradation_reason: str | None
    active_groups: tuple[Group, ...]
    status: str
    counts: Mapping[str, object]
    hits: tuple[RankedHit, ...]
    query_latency_ms: float | None
    trace: QueryTrace
    contract_version: int = CONTRACT_VERSION

    def __post_init__(self):
        for name in ("active_groups", "counts", "hits"):
            object.__setattr__(self, name, _freeze(getattr(self, name)))
