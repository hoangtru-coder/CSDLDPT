"""Run REAL preflight, inspect adapters, or execute an explicitly approved run."""
import argparse
import json
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path
import platform
import shutil
import sqlite3
from time import perf_counter

from bird_cbir.adapters.sqlite_gallery import sha256_file
from bird_cbir.evaluation import aggregate, latency_summary
from bird_cbir.models import Problem, Upload, to_contract
from bird_cbir.query import prepare
from bird_cbir.real_inputs import SAME, VISUAL, inspect_inputs, media_path
from bird_cbir.real_runtime import load_approved_real, prepare_adapters, strict_json
from bird_cbir.real_trace import describe_real_response
from bird_cbir.search import SearchEngine
from bird_cbir.similarity import distance, to_score
from bird_cbir.validators import validate_bundle
from run_evaluation import write_csv, write_json

PROFILES = ("B0_V2", "FUSION4_GLCM_V2")


def adapter_paths(args):
    if any(getattr(args, name) is None for name in ("candidate", "extraction_manifest", "profiles", "receipt")):
        raise ValueError("Cần candidate, extraction manifest, profiles và hồ sơ quyết định.")
    return dict(candidate=args.candidate, sqlite=args.sqlite, profiles=args.profiles,
                gallery_manifest=args.media_root / "gallery_manifest.csv",
                extraction_manifest=args.extraction_manifest)


def chosen_queries(args, report, *, smoke):
    queries = strict_json(args.handoff / "queries.json")["queries"]
    ignored = {entry["query_id"] for entry in report["excluded_inputs"]}
    eligible = [row for row in queries if row["id"] not in ignored]
    if smoke:
        return [next(row for row in eligible if row["cohort"] == cohort) for cohort in (SAME, VISUAL)]
    return eligible


def read_upload(query, root):
    target = media_path(root, query["file"])
    payload = target.read_bytes()
    if sha256(payload).hexdigest() != query["sha256"]:
        raise ValueError(f"Query hash changed: {query['id']}")
    return Upload(target.name, "image/jpeg", payload), target


def adapter_check(args, report, paths, receipt):
    binding = prepare_adapters(**paths, expected_hashes=receipt["sha256"])
    cases = []
    for row in chosen_queries(args, report, smoke=True):
        upload, _ = read_upload(row, args.media_root.resolve(strict=True))
        query = prepare(upload, binding.extractor, query_id=row["id"], mode="REAL")
        response = query if isinstance(query, Problem) else binding.extractor.extract(query, binding.spec)
        if isinstance(response, Problem):
            raise ValueError(f"Adapter extraction failed: {to_contract(response)}")
        checked = validate_bundle(response, binding.spec, mode="REAL")
        if isinstance(checked, Problem) or any(v.prepared is None for v in checked.groups.values()):
            raise ValueError("Extractor response does not satisfy Contract v2")
        cases.append({"query_id": row["id"], "cohort": row["cohort"],
                      "features": to_contract(checked.for_trace())})
    snap = binding.repository.open_snapshot(binding.spec.feature_version)
    return dict(report, adapter_check="PASS", adapter_cases=cases, snapshot_id=snap.snapshot_id,
                ellipse_in_gallery=sum(r.metadata["seg_method"] == "ELLIPSE" for r in snap.records))


def check_hits(result, *, snapshot, root):
    if len(result.hits) != 5 or len(result.trace.candidates) != 5:
        raise ValueError("Smoke requires five verified hits.")
    if list(result.hits) != sorted(result.hits, key=lambda hit: (-hit.score, hit.image_id)):
        raise ValueError("Rank order or tie rule is incorrect.")
    records = {record.image_id: record for record in snapshot.records}
    paths = []
    for hit, candidate in zip(result.hits, result.trace.candidates, strict=True):
        reference = candidate["reference"]
        expected = records[hit.image_id]
        if (reference.image_id, reference.image_uri, reference.content_sha256) != (
            expected.image_id, expected.image_uri, expected.content_sha256
        ) or hit.image_uri != expected.image_uri or (candidate["rank"], candidate["score"]) != (hit.rank, hit.score):
            raise ValueError("Hit, trace and gallery disagree.")
        terms = candidate["group_terms"]
        if set(terms) != set(result.active_groups) or any(
            not isclose(t["contribution"], t["score"] * t["normalized_weight"], abs_tol=1e-12)
            for t in terms.values()
        ) or not isclose(hit.score, min(1.0, fsum(t["contribution"] for t in terms.values())), abs_tol=1e-12):
            raise ValueError("Component and overall scores disagree.")
        for term in terms.values():
            d = distance(term["metric"], term["query_prepared"], term["reference_prepared"])
            if not isclose(d, term["distance"], abs_tol=1e-12) or not isclose(
                to_score(term["metric"], d, term["tau"]), term["score"], abs_tol=1e-12
            ):
                raise ValueError("Trace component distance/score cannot be reproduced.")
        path = media_path(root, expected.image_uri)
        if sha256_file(path) != expected.content_sha256:
            raise ValueError(f"Gallery media hash changed: {expected.image_id}")
        paths.append((hit, path))
    return paths


def execute(args, report, approved, *, smoke):
    from jsonschema import Draft202012Validator, ValidationError

    if args.artifacts is None:
        raise ValueError("Cần thư mục artifacts mới để lưu kết quả.")
    project = Path(__file__).resolve().parents[1]
    schema_path = project / "tests/fixtures/mock-v2/cbir-v2.schema.json"
    implementation = (
        *sorted((project / "src/bird_cbir").rglob("*.py")),
        Path(__file__).resolve(), project / "scripts/run_evaluation.py", schema_path,
    )
    signature = {"sha256": dict(approved.prepared.hashes),
                 "implementation_sha256": {p.relative_to(project).as_posix(): sha256_file(p) for p in implementation},
                 "queries_sha256": report["verified_hashes"]["queries"],
                 "query_manifest_sha256": report["verified_hashes"]["query_manifest"],
                 "approval_sha256": sha256_file(args.receipt)}
    if not smoke and (args.smoke_evidence is None or strict_json(args.smoke_evidence) != {
        "status": "PASS", "case_count": 4, **signature,
    }):
        raise ValueError("Cần smoke PASS trên đúng cấu hình đã khóa trước khi chạy batch.")
    truth_path = args.handoff / "relevance.json"
    truth = strict_json(truth_path)
    protocol = strict_json(args.receipt)["evaluation"]
    expected = {
        "method": "cub_species_and_qualitative",
        "judgments_sha256": sha256_file(truth_path),
        "split_sha256": sha256_file(args.handoff / "split-audit.json"),
    }
    if protocol != expected or expected["judgments_sha256"] != report["verified_hashes"]["judgments"]:
        raise ValueError("Evaluation inputs do not match the approved protocol.")
    if any(report["visual_judged_pairs_by_query"].values()):
        raise ValueError("Visual judgments are outside this protocol.")
    root = args.media_root.resolve(strict=True)
    snapshot = approved.prepared.repository.open_snapshot(approved.prepared.spec.feature_version)
    engine = SearchEngine(mode="REAL", approved_real=approved)
    schema = Draft202012Validator(strict_json(schema_path))
    out = args.artifacts
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "relevance.locked.json", truth)
    shutil.copyfile(args.handoff / "split-audit.json", out / "split-audit.json")
    shutil.copyfile(args.profiles, out / "profiles.json")
    write_json(out / "experiment-manifest.json", {**signature, "status": "STARTED",
                "scope": "smoke" if smoke else "batch", "snapshot_id": snapshot.snapshot_id,
                "judgments_sha256": report["verified_hashes"]["judgments"], "profiles": PROFILES,
                "python": platform.python_version(), "platform": platform.platform(),
                "timing": "one paired pass, no explicit warmup, engine wall clock; media export excluded"})
    rows = []
    example_ids = {row["id"] for row in chosen_queries(args, report, smoke=True)}
    for row in chosen_queries(args, report, smoke=smoke):
        upload, query_path = read_upload(row, root)
        for profile in PROFILES:
            started = perf_counter()
            result = engine.search(upload, profile)
            summary, trace = describe_real_response(
                result, (perf_counter()-started)*1000, profile, upload=upload, enrolled_id=row["id"],
                cohort=row["cohort"], judgment=truth["judgments"][row["id"]], snapshot=snapshot)
            try:
                schema.validate(trace["response"])
            except ValidationError as error:
                raise ValueError(f"Trace does not match Contract v2: {error.message}") from error
            folder = out / "trace" / profile
            folder.mkdir(parents=True, exist_ok=True)
            write_json(folder / f"{row['id']}.json", trace)
            if isinstance(result, Problem):
                if smoke:
                    raise ValueError(f"Smoke request failed: {result.code}")
            elif smoke or len(result.hits) == 5:
                paths = check_hits(result, snapshot=snapshot, root=root)
                if row["id"] in example_ids or row["cohort"] == VISUAL:
                    image_folder = out / "images" / profile / row["id"]
                    image_folder.mkdir(parents=True)
                    shutil.copyfile(query_path, image_folder / "query.jpg")
                    for hit, path in paths:
                        shutil.copyfile(path, image_folder / f"{hit.rank}-{hit.image_id}.jpg")
            rows.append(summary)
    write_csv(out / "per-query.csv", rows)
    write_csv(out / "failures.csv", [r for r in rows if r["failed"]], fields=list(rows[0]))
    write_json(out / "excluded-inputs.json", report["excluded_inputs"])
    if smoke:
        write_json(out / "smoke-pass.json", dict(status="PASS", case_count=len(rows), **signature))
    else:
        summaries = aggregate(rows, mode="REAL", dataset="REAL")
        summaries = [line for line in summaries if line["cohort"] != "ALL"]
        for line in summaries:
            subset = [r for r in rows if r["requested_profile"] == line["requested_profile"]
                      and line["cohort"] in ("ALL", r["cohort"])
                      and line["coverage_mode"] in ("ALL", r["coverage_mode"])]
            line["success_latency"] = latency_summary(r["observed_ms"] for r in subset if not r["failed"])
            line["failed_latency"] = latency_summary(r["observed_ms"] for r in subset if r["failed"])
        write_csv(out / "aggregate.csv", summaries)
        paired = []
        by_profile = {(row["requested_profile"], row["query_id"]): row for row in rows}
        for cohort in (SAME, VISUAL):
            baseline = [r for r in rows if r["cohort"] == cohort and r["requested_profile"] == PROFILES[0]]
            for metric in ("precision", "recall", "f1", "ap"):
                pairs = [(r[metric], by_profile[PROFILES[1], r["query_id"]][metric]) for r in baseline]
                valid = [(a, b) for a, b in pairs if a is not None and b is not None]
                n = len(valid)
                paired.append({"cohort": cohort, "metric": metric, "n": n,
                               "hsv": fsum(a for a, _ in valid) / n if n else None,
                               "fusion": fsum(b for _, b in valid) / n if n else None})
        write_csv(out / "paired-metrics.csv", paired)
    run_manifest = strict_json(out / "experiment-manifest.json")
    write_json(out / "experiment-manifest.json", dict(run_manifest, status="COMPLETE", rows=len(rows)))
    return dict(report, execution="PASS", execution_reason=None, rows=len(rows), artifacts=str(out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("handoff", "media-root", "sqlite"):
        parser.add_argument("--" + field, type=Path, required=True)
    for field in ("judgments", "output", "candidate", "extraction-manifest", "profiles",
                  "receipt", "artifacts", "smoke-evidence"):
        parser.add_argument("--" + field, type=Path)
    parser.add_argument("--judgments-sha256")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--adapter-check", action="store_true")
    action.add_argument("--smoke", action="store_true")
    action.add_argument("--run", action="store_true")
    args = parser.parse_args()
    code = 0
    try:
        report = inspect_inputs(args.handoff, args.media_root, args.sqlite, strict_json,
                                judgments_path=args.judgments, judgments_sha256=args.judgments_sha256)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
        report = {"status": "FAIL", "scope": "input preflight only", "mode": "REAL",
                  "execution": "BLOCKED", "execution_reason": "PREFLIGHT_FAILED", "detail": str(error)}
        code = 1
    else:
        if args.adapter_check or args.smoke or args.run:
            try:
                paths = adapter_paths(args)
                receipt = strict_json(args.receipt)
                if args.adapter_check:
                    report = adapter_check(args, report, paths, receipt)
                else:
                    approved = load_approved_real(approval=receipt, **paths)
                    try:
                        report = execute(args, report, approved, smoke=args.smoke)
                    except (OSError, ValueError, KeyError, TypeError, ImportError, StopIteration) as error:
                        report = dict(report, execution="BLOCKED",
                                      execution_reason="SMOKE_NOT_COMPLETED" if args.smoke else "BATCH_NOT_COMPLETED",
                                      detail=str(error))
                        code = 2
            except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, ImportError, StopIteration) as error:
                report = dict(report, execution="BLOCKED", execution_reason="INTEGRATION_REQUIRED",
                              detail=str(error))
                code = 2
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=True, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
