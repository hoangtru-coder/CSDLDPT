"""Prepare a reproducible REAL trace and MS06 row once an approved engine responds."""
from hashlib import sha256
from math import isfinite

from .evaluation import describe_result, eligible_references
from .fusion import PROFILES_BY_CONTRACT
from .models import Problem, SearchResult


def describe_real_response(result, observed_ms, profile, *, upload, enrolled_id, cohort, judgment, snapshot):
    """Keep the ranking in engine order and evaluate over the common locked universe."""
    if (not isinstance(result, (SearchResult, Problem)) or result.mode != "REAL"
            or result.contract_version != 2 or snapshot.contract_version != 2
            or snapshot.spec.feature_version.startswith("mock-") or profile not in PROFILES_BY_CONTRACT[2]
            or not isfinite(observed_ms) or observed_ms < 0):
        raise ValueError("Phản hồi hoặc cấu hình REAL sai hợp đồng.")
    if isinstance(result, Problem) and result.code in {
        "INTEGRATION_REQUIRED", "INVALID_PROFILE", "VERSION_MISMATCH", "SNAPSHOT_INVALID",
    }:
        raise ValueError(f"Lỗi cấu hình cấp lần chạy: {result.code}.")
    digest = sha256(upload.raw_bytes).hexdigest()
    eligible = eligible_references(snapshot, upload, digest)
    if isinstance(result, SearchResult) and (
        result.trace.query.content_sha256 != digest or result.trace.query.query_id != result.query_id
        or result.trace.query.source_image_id != upload.source_image_id
        or result.trace.query.feature_version != snapshot.spec.feature_version
        or result.trace.query.image_uri.startswith("mock:")
        or result.active_groups != PROFILES_BY_CONTRACT[2][profile]
        or result.coverage_mode != "REQUESTED" or result.effective_profile != profile
    ):
        raise ValueError("Trace hoặc nhóm hoạt động không khớp truy vấn đã khóa.")
    labels = judgment["labels"]
    if labels is not None:
        eligible_set = set(eligible)
        labels = {key: label for key, label in labels.items() if key in eligible_set}
    row, detail, _ = describe_result(
        result, observed_ms, profile, enrolled_id=enrolled_id, cohort=cohort, eligible=eligible,
        labels=labels, complete=judgment["complete"], snapshot_id=snapshot.snapshot_id,
        feature_version=snapshot.spec.feature_version, snapshot_size=len(snapshot.records), dataset="REAL",
    )
    trace = {
        "dataset": "REAL", "query_id": enrolled_id, "cohort": cohort, "requested_profile": profile,
        "query_sha256": digest, "snapshot_id": snapshot.snapshot_id, "observed_ms": observed_ms,
        "response": detail,
    }
    return row, trace
