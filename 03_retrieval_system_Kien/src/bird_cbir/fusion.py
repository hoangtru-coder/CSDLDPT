"""Resolve a profile once per query and combine already normalized scores."""
import json
from dataclasses import dataclass, replace
from math import fsum, isfinite
from pathlib import Path
from types import MappingProxyType
from collections.abc import Mapping

from .models import CONTRACT_VERSION, GROUPS, GROUPS_V2, FeatureState, Problem, supported_contract
from .similarity import GLCM_METRIC, ROUNDING_TOLERANCE, finite_number
from .validators import METRICS, nonempty_string

PROFILES_BY_CONTRACT = {
    1: {"B0": GROUPS[:1], "FUSION3": GROUPS[:3], "FUSION4": GROUPS},
    2: {"B0_V2": GROUPS_V2[:1], "FUSION4_GLCM_V2": GROUPS_V2, "B0_A01A08": GROUPS_V2[:1], "FUSION4_A01A08": GROUPS_V2},
}
PROFILE_GROUPS = {**PROFILES_BY_CONTRACT[1], **PROFILES_BY_CONTRACT[2]}
FALLBACK_STATES = frozenset(("MISSING", "UNSUPPORTED"))


@dataclass(frozen=True)
class ProfileTerm:
    group: str
    metric: str
    tau: float | None
    weight: float


@dataclass(frozen=True)
class Profile:
    profile_id: str
    terms: tuple[ProfileTerm, ...]
    fallback: bool


@dataclass(frozen=True)
class ProfileSet:
    feature_version: str
    profiles: Mapping[str, Profile]
    contract_version: int = CONTRACT_VERSION


@dataclass(frozen=True)
class EffectiveProfile:
    requested: str
    effective: str
    terms: tuple[ProfileTerm, ...]
    weights: tuple[float, ...]
    reason: str | None = None


def _weights(terms):
    total = fsum(term.weight for term in terms)
    if total <= 0 or not isfinite(total):
        raise ValueError("Tổng trọng số không hợp lệ.")
    normalized = tuple(term.weight / total for term in terms)
    if any(weight <= 0 or not isfinite(weight) for weight in normalized):
        raise ValueError("Trọng số chuẩn hóa không biểu diễn được dưới dạng số dương hữu hạn.")
    return normalized


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Trùng khóa cấu hình.")
    return result


def load_profiles(path: Path, *, mode="MOCK") -> ProfileSet:
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_object)
    if not isinstance(data, dict) or set(data) != {"kind", "mode", "contract_version", "feature_version", "profiles"}:
        raise ValueError("Hồ sơ cấu hình sai cấu trúc.")
    version = data["feature_version"]
    if (
        data["kind"] != "Profiles" or mode not in ("MOCK", "REAL") or data["mode"] != mode
        or not supported_contract(data["contract_version"])
        or not nonempty_string(version) or version.startswith("mock-") != (mode == "MOCK")
        or (mode == "REAL" and data["contract_version"] != 2)
        or not isinstance(data["profiles"], list) or not data["profiles"]
    ):
        raise ValueError("Phiên bản hoặc chế độ cấu hình không hợp lệ.")
    profiles = {}
    for entry in data["profiles"]:
        profile = _parse_profile(entry, data["contract_version"])
        if profile.profile_id in profiles:
            raise ValueError("Trùng profile_id.")
        profiles[profile.profile_id] = profile
    if any(p.fallback for p in profiles.values()) and "FUSION3" not in profiles:
        raise ValueError("Thiếu profile đích FUSION3.")
    return ProfileSet(version, MappingProxyType(profiles), data["contract_version"])


def _parse_profile(entry, contract_version):
    groups_for_contract = PROFILES_BY_CONTRACT[contract_version]
    if not isinstance(entry, dict) or set(entry) != {"profile_id", "groups", "fallback"}:
        raise ValueError("Profile sai cấu trúc.")
    name, group_config, fallback = entry["profile_id"], entry["groups"], entry["fallback"]
    if not isinstance(name, str) or name not in groups_for_contract or not isinstance(group_config, list):
        raise ValueError("Profile hoặc danh sách nhóm không hợp lệ.")
    expected = groups_for_contract[name]
    terms = {}
    for item in group_config:
        if not isinstance(item, dict) or set(item) != {"group", "metric", "tau", "weight"}:
            raise ValueError("Cấu hình nhóm sai cấu trúc.")
        group, metric, tau = item["group"], item["metric"], item["tau"]
        if not isinstance(group, str) or group not in expected or group in terms or metric != METRICS[group]:
            raise ValueError("Nhóm hoặc metric không hợp lệ.")
        weight = finite_number(item["weight"])
        if weight <= 0:
            raise ValueError("Weight phải dương.")
        if metric in ("hist_l1", GLCM_METRIC):
            if tau is not None:
                raise ValueError("Tau phải null đối với metric tuyến tính bị chặn.")
        else:
            tau = finite_number(tau)
            if tau <= 0:
                raise ValueError("Tau phải dương.")
        terms[group] = ProfileTerm(group, metric, tau, weight)
    if set(terms) != set(expected):
        raise ValueError("Thiếu nhóm bắt buộc trong profile.")
    ordered = tuple(terms[group] for group in expected)
    _weights(ordered)
    if fallback is not None:
        if (
            name != "FUSION4" or not isinstance(fallback, dict)
            or set(fallback) != {"when_group", "states", "profile_id"}
            or fallback["when_group"] != "morphology" or fallback["profile_id"] != "FUSION3"
            or not isinstance(fallback["states"], list)
            or sorted(fallback["states"], key=str) != sorted(FALLBACK_STATES)
        ):
            raise ValueError("Quy tắc hạ cấp không hợp lệ.")
    return Profile(name, ordered, fallback is not None)


def resolve_profile(profile: Profile, query) -> EffectiveProfile | Problem:
    terms = profile.terms
    effective, reason = profile.profile_id, None
    morph = query.groups.get("morphology")
    if profile.fallback and morph is not None and morph.state in FALLBACK_STATES:
        terms = tuple(term for term in terms if term.group != "morphology")
        effective, reason = "FUSION3", morph.reason
    for term in terms:
        group = query.groups[term.group]
        if group.state != FeatureState.OK:
            return Problem(
                query.mode, "REQUIRED_FEATURE_UNAVAILABLE", "Thiếu đặc trưng bắt buộc của truy vấn.",
                query.raw.query_id, {"group": term.group, "state": group.state, "reason": group.reason},
            )
    return EffectiveProfile(profile.profile_id, effective, terms, _weights(terms), reason)


def fuse(scores: Mapping[str, float], profile: EffectiveProfile) -> tuple[float, tuple[float, ...]]:
    if set(scores) != {term.group for term in profile.terms}:
        raise ValueError("Điểm phải khớp tập nhóm hiệu dụng.")
    components = tuple(finite_number(scores[term.group]) for term in profile.terms)
    if any(not 0 <= score <= 1 for score in components):
        raise ValueError("Điểm thành phần ngoài [0,1].")
    contributions = tuple(a * s for a, s in zip(profile.weights, components, strict=True))
    total = fsum(contributions)
    if not 0 <= total <= 1 + ROUNDING_TOLERANCE:
        raise ValueError("Điểm tổng hợp ngoài miền.")
    return min(total, 1.0), contributions

