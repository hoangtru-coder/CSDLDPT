"""Exact retrieval over one immutable feature snapshot."""
import logging
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .fusion import fuse, load_profiles, resolve_profile
from .models import (
    FeatureRecord, FeatureSpec, FeatureState, GallerySnapshot, Problem, QueryFeatures,
    QueryTrace, RankedHit, SearchResult, Upload, supported_contract,
)
from .ports import FeatureExtractor, FeatureRepository, ImageDecoder
from .query import prepare
from .similarity import glcm_normalization
from .validators import (
    ValidatedBundle, check_runtime_mode, compare_group, nonempty_string, spec_issue, validate_bundle,
)

TOP_K = 5
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoredCandidate:
    reference: ValidatedBundle
    score: float
    group_terms: dict


def rank_top5(scored: list[ScoredCandidate]) -> tuple[RankedHit, ...]:
    best = sorted(scored, key=lambda row: (-row.score, row.reference.raw.image_id))[:TOP_K]
    return tuple(
        RankedHit(rank, row.reference.raw.image_id, row.reference.raw.image_uri, row.score)
        for rank, row in enumerate(best, 1)
    )


class SearchEngine:
    def __init__(self, *, mode: str, profiles_path: Path | None = None,
                 repository: FeatureRepository | None = None,
                 extractor: FeatureExtractor | None = None, decoder: ImageDecoder | None = None,
                 approved_real=None):
        self._config_problem = check_runtime_mode(mode)
        self._mode = mode
        self._repository, self._extractor, self._decoder = repository, extractor, decoder
        self._profiles = None
        if approved_real is not None:
            from .real_runtime import ApprovedReal

            if mode != "REAL" or not isinstance(approved_real, ApprovedReal) or any(
                choice is not None for choice in (profiles_path, repository, extractor, decoder)
            ):
                raise ValueError("REAL requires one approved adapter binding.")
            self._repository = approved_real.prepared.repository
            self._extractor = self._decoder = approved_real.prepared.extractor
            self._profiles = approved_real.profiles
            self._config_problem = None
            return
        if self._config_problem is not None:
            return
        if any(port is None for port in (repository, extractor, decoder)):
            self._config_problem = Problem(mode, "INTEGRATION_REQUIRED", "Thiếu adapter MOCK.")
            return
        try:
            if profiles_path is None:
                raise ValueError("Thiếu đường dẫn cấu hình profile.")
            self._profiles = load_profiles(profiles_path)
        except (OSError, ValueError, OverflowError):
            self._config_problem = Problem(mode, "INVALID_PROFILE", "Không đọc được cấu hình profile hợp lệ.")

    def search(self, upload: Upload, requested_profile: str) -> SearchResult | Problem:
        result = self._search(upload, requested_profile)
        if isinstance(result, Problem) and self._profiles is not None:
            return replace(result, contract_version=self._profiles.contract_version)
        return result

    def _search(self, upload: Upload, requested_profile: str) -> SearchResult | Problem:
        started = perf_counter()
        if self._config_problem is not None:
            return self._config_problem
        query_id = uuid4().hex

        profile = self._profiles.profiles.get(requested_profile) if isinstance(requested_profile, str) else None
        if profile is None:
            return Problem(self._mode, "INVALID_PROFILE", "Profile yêu cầu không được hỗ trợ.", query_id)
        query_input = prepare(upload, self._decoder, query_id=query_id, mode=self._mode)
        if isinstance(query_input, Problem):
            return replace(query_input, query_id=query_id, mode=self._mode)

        prepared_at = perf_counter()
        version = self._profiles.feature_version
        try:
            snapshot = self._repository.open_snapshot(version)
        except OSError:
            return Problem(self._mode, "REPOSITORY_UNAVAILABLE", "Không đọc được snapshot.", query_id)
        if isinstance(snapshot, Problem):
            return replace(snapshot, query_id=query_id, mode=self._mode)
        if (
            not isinstance(snapshot, GallerySnapshot) or not nonempty_string(snapshot.snapshot_id)
            or not isinstance(snapshot.spec, FeatureSpec)
            or not supported_contract(snapshot.contract_version)
        ):
            return Problem(self._mode, "SNAPSHOT_INVALID", "Snapshot sai hợp đồng.", query_id)
        issue = spec_issue(snapshot.spec)
        if (
            snapshot.spec.feature_version != version or issue == "VERSION_MISMATCH"
            or snapshot.contract_version != self._profiles.contract_version
            or snapshot.spec.contract_version != snapshot.contract_version
        ):
            return Problem(self._mode, "VERSION_MISMATCH", "Snapshot không khớp phiên bản cấu hình.", query_id)
        if issue:
            return Problem(self._mode, "SNAPSHOT_INVALID", "Đặc tả snapshot không hợp lệ.", query_id)

        opened_at = perf_counter()
        try:
            raw_query = self._extractor.extract(query_input, snapshot.spec)
        except OSError:
            return Problem(self._mode, "EXTRACTION_FAILED", "Không đọc được đặc trưng truy vấn.", query_id)
        if isinstance(raw_query, Problem):
            return replace(raw_query, query_id=query_id, mode=self._mode)
        if not isinstance(raw_query, QueryFeatures) or any(
            getattr(raw_query, field) != getattr(query_input, field)
            for field in ("query_id", "image_uri", "content_sha256", "source_image_id")
        ):
            return Problem(self._mode, "EXTRACTION_FAILED", "Nguồn gốc đặc trưng truy vấn không khớp.", query_id)
        query = validate_bundle(raw_query, snapshot.spec, mode=self._mode)
        if isinstance(query, Problem):
            return query
        effective = resolve_profile(profile, query)
        if isinstance(effective, Problem):
            return effective

        extracted_at = perf_counter()
        seen, excluded, scored = set(), Counter(), []
        try:
            for record in snapshot.records:
                image_id = getattr(record, "image_id", None)
                if nonempty_string(image_id):
                    if image_id in seen:
                        return Problem(self._mode, "SNAPSHOT_INVALID", "Snapshot có ID trùng.", query_id, {"reason": "DUPLICATE_ID"})
                    seen.add(image_id)
                row, reason = self._score_record(record, query, effective)
                if row is None:
                    excluded[reason] += 1
                    LOGGER.debug("Loại ứng viên query=%s image_id=%r reason=%s", query_id, image_id, reason)
                else:
                    scored.append(row)
        except OSError:
            return Problem(self._mode, "REPOSITORY_UNAVAILABLE", "Đọc snapshot bị gián đoạn.", query_id)

        hits = rank_top5(scored)
        ranked_at = perf_counter()
        active = tuple(term.group for term in effective.terms)
        by_id = {row.reference.raw.image_id: row for row in scored}
        candidates = tuple({
            "rank": hit.rank, "score": hit.score,
            "reference": by_id[hit.image_id].reference.for_trace(),
            "group_terms": by_id[hit.image_id].group_terms,
        } for hit in hits)
        trace = QueryTrace(query.for_trace(), candidates, {
            "prepare": (prepared_at - started) * 1000,
            "snapshot": (opened_at - prepared_at) * 1000,
            "extract": (extracted_at - opened_at) * 1000,
            "compare_rank": (ranked_at - extracted_at) * 1000,
            "trace": (perf_counter() - ranked_at) * 1000,
        })
        result = SearchResult(
            mode=self._mode, query_id=query_id, snapshot_id=snapshot.snapshot_id,
            feature_version=version, contract_version=snapshot.contract_version, requested_profile=effective.requested,
            effective_profile=effective.effective, active_groups=active,
            coverage_mode="DEGRADED" if effective.reason is not None else "REQUESTED",
            degradation_reason=effective.reason, status="COMPLETE" if len(hits) == TOP_K else "INSUFFICIENT_CANDIDATES",
            counts={"scanned": len(scored) + sum(excluded.values()), "scored": len(scored), "excluded": dict(excluded)},
            hits=hits, query_latency_ms=None, trace=trace,
        )
        return replace(result, query_latency_ms=(perf_counter() - started) * 1000)

    def _score_record(self, record, query, effective):
        if not isinstance(record, FeatureRecord) or not nonempty_string(record.image_id):
            return None, "INVALID_RECORD"
        if record.image_id == query.raw.source_image_id or (
            record.content_sha256 is not None and record.content_sha256 == query.raw.content_sha256
        ):
            return None, "SELF_MATCH"
        candidate = validate_bundle(record, query.spec, mode=self._mode)
        if isinstance(candidate, Problem):
            return None, candidate.code if candidate.code == "VERSION_MISMATCH" else "INVALID_RECORD"
        if any(candidate.groups[term.group].state != FeatureState.OK for term in effective.terms):
            return None, "ACTIVE_FEATURE_UNAVAILABLE"

        comparisons = {
            term.group: compare_group(query, candidate, term.group, tau=term.tau)
            for term in effective.terms
        }
        if any(result.error is not None or result.score is None for result in comparisons.values()):
            return None, "NUMERIC_ERROR"
        try:
            score, contributions = fuse({group: result.score for group, result in comparisons.items()}, effective)
        except (ValueError, OverflowError):
            return None, "NUMERIC_ERROR"

        terms = {}
        for term, weight, contribution in zip(effective.terms, effective.weights, contributions, strict=True):
            result = comparisons[term.group]
            terms[term.group] = {
                "metric": result.metric, "tau": result.tau, "distance": result.distance, "score": result.score,
                "raw_weight": term.weight, "normalized_weight": weight, "contribution": contribution,
                "query_prepared": result.query.prepared, "reference_prepared": result.reference.prepared,
            }
            if term.group == "glcm":
                terms[term.group]["normalization"] = glcm_normalization()
        return ScoredCandidate(candidate, score, terms), None
