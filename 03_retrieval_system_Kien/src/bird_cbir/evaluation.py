"""MS02 ranked retrieval protocol, independent of UI and search scoring."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import ceil, fsum
from statistics import median
from time import perf_counter
from collections.abc import Mapping

from .models import Problem, SearchResult, Upload, to_contract
from .validators import nonempty_string

TOP_K = 5
METRICS = ("precision", "recall", "f1", "ap")


@dataclass(frozen=True)
class Metrics:
    precision: float | None
    recall: float | None
    f1: float | None
    ap: float | None
    relevant_total: int | None
    status: str


def metrics_at_k(ranked, eligible, labels: Mapping[str, int] | None, *, complete=False, failed=False, k=TOP_K):
    """Score binary labels against an independently supplied eligible universe."""
    ranked, eligible = tuple(ranked), tuple(eligible)
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    for ids in (ranked, eligible):
        if any(not nonempty_string(i) for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Empty or duplicate reference ID")
    universe = set(eligible)
    if not set(ranked) <= universe or len(ranked) > k or (failed and ranked):
        raise ValueError("Ranking violates the evaluation universe or Top-k")
    if type(complete) is not bool or type(failed) is not bool:
        raise ValueError("Judgment flags must be booleans")
    if labels is None:
        if complete:
            raise ValueError("Complete judgments must be explicit")
        return Metrics(None, None, None, None, None, "MISSING_GROUND_TRUTH")
    if not isinstance(labels, Mapping) or not set(labels) <= universe or any(
        type(v) is not int or v not in (0, 1) for v in labels.values()
    ):
        raise ValueError("Invalid or ineligible judgment")
    if complete and set(labels) != universe:
        raise ValueError("Complete judgments must cover the eligible universe")
    total = sum(labels.values()) if complete else None
    if any(i not in labels for i in ranked) or (not complete and not labels):
        return Metrics(None, None, None, None, total, "UNJUDGED_HIT" if ranked else "MISSING_GROUND_TRUTH")
    found = 0
    terms = []
    for rank, item in enumerate(ranked, 1):
        if labels[item]:
            found += 1
            terms.append(found / rank)
    p = found / k
    recall = found / total if total else None
    ap = fsum(terms) / min(k, total) if total else None
    f1 = None if recall is None else (2 * p * recall / (p + recall) if p + recall else 0.0)
    status = "FAILED_WITH_GROUND_TRUTH" if failed else (
        "NO_RELEVANT" if total == 0 else "COMPLETE" if complete else "POOLED"
    )
    return Metrics(p, recall, f1, ap, total, status)


def eligible_references(snapshot, upload: Upload, fingerprint: str):
    ids = tuple(record.image_id for record in snapshot.records)
    if any(not nonempty_string(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Snapshot IDs must be unique and nonempty for evaluation")
    return tuple(
        row.image_id for row in snapshot.records
        if row.image_id != upload.source_image_id and row.content_sha256 != fingerprint
    )


class SplitConflict(ValueError):
    """A concrete split violation, distinct from missing linkage evidence."""

    status = "FAIL"


def check_splits(entries):
    """Reject conflicts and report gaps in independently supplied linkage metadata."""
    seen_ids = {}
    owners = {}
    missing = {"sha256": [], "duplicate_group": []}
    count = 0
    splits = set()
    for entry in entries:
        image_id, split = entry["image_id"], entry["split"]
        if not nonempty_string(image_id) or split not in ("gallery", "validation", "test"):
            raise ValueError("Invalid split identity")
        if image_id in seen_ids:
            raise SplitConflict(f"Duplicate image_id {image_id!r}: {seen_ids[image_id]} and {split}")
        seen_ids[image_id] = split
        splits.add(split)
        count += 1
        for field in missing:
            value = entry.get(field)
            if value is None:
                missing[field].append({"image_id": image_id, "split": split})
                continue
            if not nonempty_string(value):
                raise ValueError(f"Invalid split key {field}: {image_id!r} ({split})")
            key = (field, value)
            prior_id, prior_split = owners.setdefault(key, (image_id, split))
            if prior_split != split:
                raise SplitConflict(
                    f"Cross-split leakage via {field} {value!r}: "
                    f"{prior_id!r} ({prior_split}) and {image_id!r} ({split})"
                )
    return {
        "status": "UNVERIFIED" if any(missing.values()) or len(splits) < 2 else "PASS",
        "checked_entries": count,
        "checked_splits": sorted(splits),
        "missing_sha256": missing["sha256"],
        "missing_duplicate_group": missing["duplicate_group"],
    }


def evaluate_query(engine, upload, profile, *, enrolled_id, cohort, eligible, labels, complete,
                   snapshot_id, feature_version, snapshot_size, include_trace=True):
    started = perf_counter()
    result = engine.search(upload, profile)
    observed_ms = (perf_counter() - started) * 1000
    if not isinstance(result, (SearchResult, Problem)) or result.mode != "MOCK":
        raise ValueError("MS06 runner only accepts MOCK responses")
    return describe_result(result, observed_ms, profile, enrolled_id=enrolled_id, cohort=cohort,
                           eligible=eligible, labels=labels, complete=complete, snapshot_id=snapshot_id,
                           feature_version=feature_version, snapshot_size=snapshot_size, dataset="SYNTHETIC")


def describe_result(result, observed_ms, profile, *, enrolled_id, cohort, eligible, labels, complete,
                    snapshot_id, feature_version, snapshot_size, dataset):
    """Apply MS06 ranking, universe and metric rules to an already mode-checked response."""
    failed = isinstance(result, Problem)
    ranked = () if failed else tuple(hit.image_id for hit in result.hits)
    if not failed:
        if (result.snapshot_id, result.feature_version, result.requested_profile) != (
            snapshot_id, feature_version, profile
        ) or tuple(hit.rank for hit in result.hits) != tuple(range(1, len(ranked) + 1)):
            raise ValueError("SearchResult differs from the locked experiment")
        scanned, scored = result.counts["scanned"], result.counts["scored"]
        excluded = dict(result.counts["excluded"])
        if (
            scanned != snapshot_size or scored > len(eligible) or len(ranked) != min(TOP_K, scored)
            or scanned != scored + sum(excluded.values())
        ):
            raise ValueError("Inconsistent search coverage or counts")
    else:
        scanned = scored = None
        excluded = {}
    metrics = metrics_at_k(ranked, eligible, labels, complete=complete, failed=failed)
    row = dict(
        query_id=enrolled_id, search_query_id=result.query_id, cohort=cohort, mode=result.mode, dataset=dataset,
        requested_profile=profile, effective_profile=None if failed else result.effective_profile,
        coverage_mode="FAILED" if failed else result.coverage_mode,
        degradation_reason=None if failed else result.degradation_reason,
        active_groups=[] if failed else list(result.active_groups), ranked_ids=list(ranked),
        eligible=len(eligible), scanned=scanned, scored=scored, excluded=excluded,
        coverage=scored / len(eligible) if scored is not None and eligible else None,
        failed=failed, short=not failed and len(ranked) < TOP_K, problem_code=result.code if failed else None,
        engine_latency_ms=None if failed else result.query_latency_ms, observed_ms=observed_ms,
    )
    row.update(asdict(metrics))
    details = to_contract(result)
    timings = {} if failed else details["trace"]["timings_ms"] or {}
    # The legacy include_trace argument is retained; complete DTOs always include trace.
    return row, details, timings


def aggregate(rows, *, mode="MOCK", dataset="SYNTHETIC"):
    buckets = defaultdict(list)
    for row in rows:
        key = (row["requested_profile"], row["cohort"])
        for cohort in (key[1], "ALL"):
            buckets[(key[0], cohort, "ALL")].append(row)
            buckets[(key[0], cohort, row["coverage_mode"])].append(row)
    output = []
    for (profile, cohort, coverage), subset in sorted(buckets.items()):
        item = dict(mode=mode, dataset=dataset, requested_profile=profile, cohort=cohort,
                    coverage_mode=coverage, queries=len(subset),
                    failed=sum(r["failed"] for r in subset), short=sum(r["short"] for r in subset),
                    degraded=sum(r["coverage_mode"] == "DEGRADED" for r in subset),
                    failure_rate=sum(r["failed"] for r in subset) / len(subset))
        for metric in (*METRICS, "coverage"):
            values = [r[metric] for r in subset if r[metric] is not None]
            name = "map" if metric == "ap" else metric
            item[name] = fsum(values) / len(values) if values else None
            item[name + "_n"] = len(values)
        output.append(item)
    return output


def latency_summary(values):
    values = sorted(values)
    return {
        "n": len(values),
        "median_ms": median(values) if values else None,
        "p95_ms": values[ceil(.95 * len(values)) - 1] if len(values) >= 20 else None,
    }
