"""Validate the shared contract and preserve both raw and prepared features."""
from collections.abc import Mapping
from dataclasses import dataclass, replace
import re
from types import MappingProxyType

from .canonical_features import canonical_group_issues, declared_contract
from .models import (
    GROUPS_BY_VERSION, FeatureBundle, FeatureRecord, FeatureSpec, supported_contract,
    FeatureState, FeatureValue, GroupSpec, MetricId, Mode, Problem, QueryFeatures, Vector,
)
from .similarity import (
    GLCM_ENCODING, GLCM_METRIC, GLCM_ORDER, FeatureError, distance, finite_number, finite_vector,
    prepare_glcm, prepare_histogram, to_score, valid_glcm_normalization,
)

ENCODINGS = {
    "hsv": ("histogram_counts", "histogram_l1"),
    "lbp": ("histogram_counts", "histogram_l1"),
    "hu": ("hu_raw", "hu_signed_log"),
    "morphology": ("ratios",),
    "glcm": (GLCM_ENCODING,),
}
METRICS = {
    "hsv": "hist_l1", "lbp": "hist_l1", "hu": "hu_l1", "morphology": "ratio_abs", "glcm": GLCM_METRIC,
}
V2_DIMENSIONS = {"hsv": 128, "lbp": 59, "hu": 7, "glcm": 6}
HU_ORDER = tuple(f"hu{i}" for i in range(1, 8))


def nonempty_string(value):
    return isinstance(value, str) and bool(value.strip())


def _nullable_string(value):
    return value is None or nonempty_string(value)


def valid_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _valid_json(value):
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _valid_json(v) for k, v in value.items())
    if isinstance(value, tuple):
        return all(_valid_json(item) for item in value)
    if value is None or isinstance(value, (str, bool)):
        return True
    try:
        finite_number(value)
    except FeatureError:
        return False
    return True


def _metadata(value):
    return isinstance(value, Mapping) and _valid_json(value)


def spec_issue(spec: FeatureSpec) -> str | None:
    if not supported_contract(spec.contract_version):
        return "VERSION_MISMATCH"
    if not nonempty_string(spec.feature_version) or not _metadata(spec.preprocessing):
        return "INVALID_SPEC"
    declared = declared_contract(spec.feature_version)
    if declared is not None and declared != spec.contract_version:
        return "VERSION_MISMATCH"
    if not isinstance(spec.groups, Mapping) or set(spec.groups) != set(GROUPS_BY_VERSION[spec.contract_version]):
        return "INVALID_SPEC"
    for group, entry in spec.groups.items():
        if not isinstance(entry, GroupSpec) or entry.encoding not in ENCODINGS[group]:
            return "INVALID_SPEC"
        if type(entry.dimension) is not int or entry.dimension < 1:
            return "INVALID_SPEC"
        if group in ("hu", "morphology") and entry.dimension != {"hu": 7, "morphology": 1}[group]:
            return "INVALID_SPEC"
        order = entry.component_order
        if not isinstance(order, tuple) or len(order) != entry.dimension:
            return "INVALID_SPEC"
        if not all(nonempty_string(item) for item in order) or len(set(order)) != len(order):
            return "INVALID_SPEC"
        if not _metadata(entry.definition):
            return "INVALID_SPEC"
        if spec.contract_version == 2:
            if entry.dimension != V2_DIMENSIONS[group] or any(canonical_group_issues(group, entry)):
                return "INVALID_SPEC"
            if group in ("hsv", "lbp") and entry.encoding != "histogram_l1":
                return "INVALID_SPEC"
            if group == "hu" and (entry.encoding != "hu_signed_log" or order != HU_ORDER):
                return "INVALID_SPEC"
            if group == "glcm" and (
                order != GLCM_ORDER or not valid_glcm_normalization(entry.definition.get("normalization"))
            ):
                return "INVALID_SPEC"
    return None


@dataclass(frozen=True)
class ValidatedGroup:
    raw: FeatureValue | None
    state: FeatureState
    prepared: Vector | None
    reason: str | None = None


@dataclass(frozen=True)
class ValidatedBundle:
    raw: FeatureBundle
    spec: FeatureSpec
    groups: Mapping[str, ValidatedGroup]
    mode: Mode

    def for_trace(self) -> FeatureBundle:
        """Project validated groups onto a JSON-safe copy of the source bundle."""
        groups = {
            name: group.raw if group.state == FeatureState.OK
            else FeatureValue(group.state, None, group.reason)
            for name, group in self.groups.items()
        }
        return replace(self.raw, groups=groups)


def _validate_group(raw: FeatureValue | None, spec: GroupSpec) -> ValidatedGroup:
    if not isinstance(raw, FeatureValue):
        return ValidatedGroup(None, FeatureState.INVALID, None, "MISSING_GROUP" if raw is None else "INVALID_TYPE")
    try:
        state = FeatureState(raw.state)
        if state != FeatureState.OK:
            if raw.values is not None or not nonempty_string(raw.reason):
                raise FeatureError("INVALID_FEATURE_STATE")
            return ValidatedGroup(raw, state, None, raw.reason)
        if raw.reason is not None:
            raise FeatureError("INVALID_FEATURE_STATE")
        values = finite_vector(raw.values, spec.dimension)
        if spec.encoding.startswith("histogram_"):
            values = prepare_histogram(values, spec.encoding)
        elif spec.encoding == GLCM_ENCODING:
            values = prepare_glcm(values)
        elif spec.encoding == "ratios" and min(values) < 0:
            raise FeatureError("INVALID_RATIO")
    except FeatureError as error:
        return ValidatedGroup(raw, FeatureState.INVALID, None, error.code)
    except ValueError:
        return ValidatedGroup(raw, FeatureState.INVALID, None, "INVALID_FEATURE_STATE")
    return ValidatedGroup(raw, FeatureState.OK, values)


def _identity_valid(bundle):
    if isinstance(bundle, (FeatureRecord, QueryFeatures)):
        if not nonempty_string(bundle.image_uri):
            return False
        if bundle.content_sha256 is not None and not valid_sha256(bundle.content_sha256):
            return False
        if isinstance(bundle, FeatureRecord):
            return nonempty_string(bundle.image_id) and _nullable_string(bundle.species_label)
        return (
            nonempty_string(bundle.query_id)
            and _nullable_string(bundle.source_image_id)
            and _nullable_string(bundle.preprocessed_uri)
        )
    return True


class _InferredMode:
    """Internal default used only when the caller omits mode."""


_INFER_MODE = _InferredMode()


def _require_mode(mode: object) -> Mode:
    if isinstance(mode, str):
        if mode == "MOCK":
            return "MOCK"
        if mode == "REAL":
            return "REAL"
    raise ValueError("mode phải là MOCK hoặc REAL")


def check_runtime_mode(mode: object) -> Problem | None:
    """Check deployment configuration before selecting today's adapters."""
    if _require_mode(mode) == "REAL":
        return Problem("REAL", "INTEGRATION_REQUIRED", "Chưa có adapter REAL.")
    return None


def validate_bundle(
    bundle: FeatureBundle, spec: FeatureSpec, *, mode: Mode | _InferredMode = _INFER_MODE
) -> ValidatedBundle | Problem:
    fixture_spec = isinstance(spec.feature_version, str) and spec.feature_version.startswith("mock-")
    mode = ("MOCK" if fixture_spec else "REAL") if mode is _INFER_MODE else _require_mode(mode)
    query_id = getattr(bundle, "query_id", None)
    if not nonempty_string(query_id):
        query_id = None
    issue = spec_issue(spec)
    if issue == "VERSION_MISMATCH" or not supported_contract(bundle.contract_version) or (
        bundle.contract_version != spec.contract_version
    ):
        return Problem(mode, "VERSION_MISMATCH", "Phiên bản hợp đồng không tương thích.", query_id)
    if issue:
        return Problem(mode, "SNAPSHOT_INVALID", "Đặc tả nhóm không hợp lệ.", query_id, {"reason": issue})
    if bundle.feature_version != spec.feature_version or fixture_spec != (mode == "MOCK"):
        return Problem(mode, "VERSION_MISMATCH", "Phiên bản đặc trưng hoặc chế độ không khớp.", query_id)
    metadata = getattr(bundle, "metadata", {})
    if not _identity_valid(bundle) or not _metadata(metadata):
        return Problem(mode, "INVALID_RECORD", "Định danh, URI hoặc metadata không hợp lệ.", query_id)
    if mode == "REAL" and (
        metadata.get("mode") == "MOCK"
        or metadata.get("synthetic") is True
        or metadata.get("illustrative") is True
        or spec.preprocessing.get("fixture") is True
        or any(group.definition.get("fixture") is True for group in spec.groups.values())
        or getattr(bundle, "image_uri", "").startswith("mock:")
        or (getattr(bundle, "preprocessed_uri", None) or "").startswith("mock:")
    ):
        return Problem(mode, "VERSION_MISMATCH", "Dữ liệu mô phỏng không tương thích chế độ REAL.", query_id)
    groups = GROUPS_BY_VERSION[spec.contract_version]
    if not isinstance(bundle.groups, Mapping) or not bundle.groups or set(bundle.groups) - set(groups):
        details = {"reason": "INVALID_GROUP_MAP"}
        if isinstance(bundle, FeatureRecord) and nonempty_string(bundle.image_id):
            details["image_id"] = bundle.image_id
        return Problem(mode, "INVALID_RECORD", "Bản đồ nhóm không hợp lệ.", query_id, details)
    prepared = {group: _validate_group(bundle.groups.get(group), spec.groups[group]) for group in groups}
    return ValidatedBundle(bundle, spec, MappingProxyType(prepared), mode)


@dataclass(frozen=True)
class SimilarityResult:
    group: str
    mode: Mode
    feature_version: str
    metric: MetricId
    query: ValidatedGroup
    reference: ValidatedGroup
    group_spec: GroupSpec
    tau: float | None
    validation_status: str
    distance: float | None = None
    score: float | None = None
    error: str | None = None


def compare_group(query: ValidatedBundle, reference: ValidatedBundle, group: str, *,
                  tau: float | None = None) -> SimilarityResult:
    """Return one score and its evidence for a future SearchEngine."""
    absent = ValidatedGroup(None, FeatureState.INVALID, None, "MISSING_GROUP")
    left, right = query.groups.get(group, absent), reference.groups.get(group, absent)
    group_spec = query.spec.groups.get(group) or reference.spec.groups[group]
    result = SimilarityResult(
        group, query.mode, query.spec.feature_version, METRICS[group], left, right,
        group_spec, tau, "VALID",
    )
    if query.mode != reference.mode or query.spec != reference.spec:
        return replace(result, validation_status="INVALID", error="VERSION_MISMATCH")
    if any(item.state == FeatureState.INVALID for item in (left, right)):
        return replace(result, validation_status="INVALID", error="ACTIVE_FEATURE_UNAVAILABLE")
    if left.prepared is None or right.prepared is None:
        return replace(result, validation_status="UNAVAILABLE", error="ACTIVE_FEATURE_UNAVAILABLE")
    try:
        raw_distance = distance(result.metric, left.prepared, right.prepared)
    except FeatureError as error:
        return replace(result, error=error.code)
    try:
        score = to_score(result.metric, raw_distance, tau)
    except FeatureError as error:
        return replace(result, distance=raw_distance, error=error.code)
    return replace(result, distance=raw_distance, score=score)
