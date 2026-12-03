"""Run the locked MOCK experiment with the real search engine."""
import argparse
import csv
from dataclasses import replace
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import platform
from time import perf_counter

from bird_cbir.adapters.mock import MockExtractor, MockRepository
from bird_cbir.evaluation import (
    aggregate, check_splits, eligible_references, evaluate_query, latency_summary, SplitConflict, TOP_K,
)
from bird_cbir.fusion import load_profiles
from bird_cbir.models import FeatureValue, GallerySnapshot, Upload, to_contract
from bird_cbir.query import PillowImageDecoder
from bird_cbir.search import SearchEngine

PROJECT = Path(__file__).resolve().parents[1]
FIXTURES = PROJECT / "tests/fixtures"
PROFILES = PROJECT / "config/profiles.mock.json"
PROFILES_V2 = PROJECT / "config/profiles.mock-v2.json"


def profiles_path(contract_version):
    return PROFILES_V2 if contract_version == 2 else PROFILES
PHASES = ("decode_port", "repository_port", "extractor_port",
          "prepare", "snapshot", "extract", "compare_rank", "trace", "engine_latency_ms", "observed_ms")


def strict_read(path):
    def object_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path.name}")
        return result
    def invalid_constant(value):
        raise ValueError(f"Nonfinite JSON in {path.name}: {value}")
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=object_pairs,
                      parse_constant=invalid_constant)


def digest(data):
    return sha256(data).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                key: json.dumps(value, ensure_ascii=False, allow_nan=False) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            })


class TimedPort:
    """Record durations of the real port calls, without changing SearchEngine."""
    def __init__(self, call, key, observed):
        self.call, self.key, self.observed = call, key, observed

    def __call__(self, *args):
        started = perf_counter()
        try:
            return self.call(*args)
        finally:
            self.observed[self.key] = (perf_counter() - started) * 1000


def make_engine(snapshot, extractor, timings):
    from types import SimpleNamespace

    repo = SimpleNamespace(open_snapshot=TimedPort(
        MockRepository(snapshot).open_snapshot, "repository_port", timings))
    ext = SimpleNamespace(extract=TimedPort(extractor.extract, "extractor_port", timings))
    decoder = SimpleNamespace(decode=TimedPort(PillowImageDecoder().decode, "decode_port", timings))
    return SearchEngine(mode="MOCK", profiles_path=profiles_path(snapshot.contract_version), repository=repo, extractor=ext, decoder=decoder)


def load_experiment(directory):
    lock = strict_read(directory / "experiment.json")
    contract = lock.get("contract_version", 1)
    if type(contract) is not int or contract not in (1, 2):
        raise ValueError("Unknown evaluation contract")
    wanted = ["B0_V2", "FUSION4_GLCM_V2"] if contract == 2 else ["B0", "FUSION4", "FUSION3"]
    if (lock["mode"], lock["dataset"], lock["k"], lock["profiles"]) != ("MOCK", "SYNTHETIC", TOP_K, wanted):
        raise ValueError("Evaluation protocol lock is invalid")
    assets = FIXTURES / ("mock-v2" if contract == 2 else "mock")
    paths = {
        "profile_config": profiles_path(contract), "gallery": assets / "gallery.mock.json",
        "feature_spec": assets / "feature-spec.mock.json",
        "response_template": assets / "query-features.mock.json",
        "queries": directory / "queries.json", "judgments": directory / "relevance.json",
    }
    if {key: digest(path.read_bytes()) for key, path in paths.items()} != lock["sha256"]:
        raise ValueError("Experiment inputs differ from the locked checksums")
    spec = load_profiles(paths["profile_config"])
    loaded = MockRepository.from_directory(assets).open_snapshot(spec.feature_version)
    if not isinstance(loaded, GallerySnapshot) or loaded.contract_version != contract:
        raise ValueError("Invalid fixture gallery")
    absent = lock.get("missing_morphology_ids", [])
    if contract == 2 and absent:
        raise ValueError("Morphology overrides belong to Contract v1")
    if len(set(absent)) != len(absent) or not set(absent) <= {r.image_id for r in loaded.records}:
        raise ValueError("Invalid synthetic gallery overrides")
    records = tuple(
        replace(r, groups={**r.groups, "morphology": FeatureValue("MISSING", None, "SYNTHETIC_OCCLUSION")})
        if r.image_id in absent else r for r in loaded.records
    )
    snapshot = replace(loaded, snapshot_id=lock["snapshot_id"], records=records)
    queries, truth = strict_read(paths["queries"]), strict_read(paths["judgments"])
    if queries["dataset"] != "SYNTHETIC" or truth["dataset"] != "SYNTHETIC":
        raise ValueError("Missing synthetic provenance")
    enrolled = set()
    gallery = [{
        "image_id": row.image_id, "split": "gallery", "sha256": row.content_sha256,
        "duplicate_group": row.metadata.get("duplicate_group"),
    } for row in snapshot.records]
    validation = queries.get("validation", [])
    if not isinstance(validation, list):
        raise ValueError("Validation manifest must be a list")
    gallery.extend({
        "image_id": entry["id"], "split": "validation", "sha256": entry.get("sha256"),
        "duplicate_group": entry.get("duplicate_group"),
    } for entry in validation)
    responses, uploads = {}, []
    template = next(iter(MockExtractor.from_directory(assets).responses.values()))
    variants = {"standard", "different", "unregistered"}
    if contract == 1:
        variants.add("degraded")
    for item in queries["queries"]:
        identity = item["id"]
        if identity in enrolled or item["cohort"] not in {"proxy", "visual"}:
            raise ValueError("Invalid enrolled ID or cohort")
        enrolled.add(identity)
        name = item["file"]
        if not isinstance(name, str) or Path(name).name != name:
            raise ValueError("Invalid synthetic upload name")
        payload = (directory / "media" / name).read_bytes()
        fingerprint = digest(payload)
        if fingerprint != item["sha256"] or item["response"] not in variants:
            raise ValueError("Fixture content or response differs from the manifest")
        mode = item["response"]
        if mode != "unregistered":
            groups = dict(template.groups)
            if mode == "degraded":
                groups["morphology"] = FeatureValue("UNSUPPORTED", None, "SYNTHETIC_NO_LANDMARKS")
            if mode == "different":
                groups["hsv"] = FeatureValue("OK", [0.125, 0.875] + [0] * (loaded.spec.groups["hsv"].dimension - 2))
            responses[fingerprint] = replace(template, groups=groups, content_sha256=fingerprint)
        gallery.append({"image_id": identity, "split": "test", "sha256": fingerprint,
                        "duplicate_group": item.get("duplicate_group")})
        uploads.append((item, Upload(name, "image/png", payload), fingerprint))
    lock = {**lock, "leakage_audit": check_splits(gallery)}
    if set(truth["judgments"]) != enrolled:
        raise ValueError("Relevance rows must correspond to declared queries")
    return lock, snapshot, uploads, truth["judgments"], MockExtractor(snapshot.spec, responses)


def chart(path, title, points, *, maximum=None):
    """Write a static bar chart from measured or computed rows."""
    width, header, row_height = 720, 88, 36
    height = header + row_height * len(points) + 20
    high = maximum or max((v for _, v in points if v is not None), default=1) or 1
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           '<rect width="100%" height="100%" fill="#f8fbf9"/>',
           '<g font-family="Segoe UI, sans-serif" fill="#203932">',
           f'<text x="28" y="39" font-size="23">{escape(title)}</text>',
           '<text x="28" y="65" font-size="13">MOCK / SYNTHETIC</text>']
    for index, (label, value) in enumerate(points):
        y = header + index * row_height
        svg.append(f'<text x="28" y="{y+16}" font-size="14">{escape(label)}</text>')
        if value is not None:
            svg.append(f'<rect x="240" y="{y}" width="{365 * value / high:.3f}" height="23" rx="3" fill="#147765"/>')
        text = f"{value:.4f}" if value is not None else "N/A"
        svg.append(f'<text x="625" y="{y+16}" font-size="14">{text}</text>')
    path.write_text("\n".join([*svg, "</g>", "</svg>"]) + "\n", encoding="utf-8")


def run(directory, output, *, include_trace=True):
    lock, snapshot, uploads, truth, extractor = load_experiment(directory)
    timings = {}
    engine = make_engine(snapshot, extractor, timings)
    rows, results, latency = [], [], []
    warmup_ms = {}
    for profile in lock["profiles"]:
        started = perf_counter()
        engine.search(uploads[0][1], profile)
        warmup_ms[profile] = (perf_counter() - started) * 1000
    for profile in lock["profiles"]:
        for item, upload, fingerprint in uploads:
            timings.clear()
            key = item["id"]
            eligible = eligible_references(snapshot, upload, fingerprint)
            judgment = truth[key]
            if judgment["method"] not in {"synthetic_proxy", "synthetic_visual", "none"}:
                raise ValueError("Unsupported judgment provenance")
            row, result, engine_phases = evaluate_query(
                engine, upload, profile, enrolled_id=key, cohort=item["cohort"], eligible=eligible,
                labels=judgment["labels"], complete=judgment["complete"],
                snapshot_id=snapshot.snapshot_id, feature_version=snapshot.spec.feature_version,
                snapshot_size=len(snapshot.records),
                include_trace=include_trace,
            )
            rows.append(row)
            results.append({"dataset": "SYNTHETIC", "query_id": key, "requested_profile": profile, "response": result})
            phases = {**timings, **engine_phases, "engine_latency_ms": row["engine_latency_ms"],
                      "observed_ms": row["observed_ms"]}
            latency.append(dict(mode="MOCK", dataset="SYNTHETIC", query_id=key,
                                requested_profile=profile, failed=row["failed"],
                                **{phase: phases.get(phase) for phase in PHASES}))

    totals = aggregate(rows)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "per-query.csv", rows)
    write_csv(output / "aggregate.csv", totals)
    write_csv(output / "latency-per-query.csv", latency)
    failures = [r for r in rows if r["failed"]]
    write_csv(output / "failures.csv", failures, fields=list(rows[0]))
    write_json(output / "responses.json", results)
    write_json(output / "evaluation-config.json", {
        "mode": "MOCK", "dataset": "SYNTHETIC", "k": TOP_K, "feature_spec": to_contract(snapshot.spec),
        "profiles": strict_read(profiles_path(snapshot.contract_version)), "trace_included": True,
        "denominator_policy": "MS02 fixed k; eligible gallery after ID/hash self-match; AP denominator min(k,R)",
        "comparison": "same locked query/snapshot; REQUESTED and DEGRADED strata reported separately",
    })
    write_json(output / "experiment-manifest.json", {
        **lock, "definition_sha256": digest((directory / "experiment.json").read_bytes()),
        "effective_snapshot_sha256": digest(json.dumps(to_contract(snapshot), sort_keys=True, allow_nan=False).encode()),
        "gallery_size": len(snapshot.records), "query_count": len(uploads),
        "environment": {
            "python": platform.python_version(), "os": platform.platform(), "machine": platform.machine(),
            "processor": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None,
            "logical_cpus": os.cpu_count(),
        },
        "warmup_ms_by_profile": warmup_ms,
    })
    lat_summary = []
    for profile in lock["profiles"]:
        for failed in (False, True):
            subset = [r for r in latency if r["requested_profile"] == profile and r["failed"] is failed]
            for phase in PHASES:
                numbers = [r[phase] for r in subset if r[phase] is not None]
                lat_summary.append(dict(mode="MOCK", dataset="SYNTHETIC", profile=profile, failed=failed,
                                        phase=phase, **latency_summary(numbers)))
    write_csv(output / "latency-summary.csv", lat_summary)
    plot_rows = [r for r in totals if r["cohort"] == r["coverage_mode"] == "ALL"]
    for metric, title in (("precision", "Precision@5"), ("recall", "Recall@5"), ("map", "mAP@5")):
        chart(output / f"{metric}.svg", title,
              [(r["requested_profile"], r[metric]) for r in plot_rows], maximum=1)
    chart(output / "precision-by-query.svg", "Precision@5 theo truy vấn",
          [(f'{r["requested_profile"]} / {r["query_id"]}', r["precision"]) for r in rows], maximum=1)
    chart(output / "latency.svg", "Median latency thành công (ms)",
          [(r["profile"], r["median_ms"]) for r in lat_summary if not r["failed"] and r["phase"] == "engine_latency_ms"])
    print(f"Leakage audit: {lock['leakage_audit']['status']}")
    print(f"MOCK / SYNTHETIC: {len(uploads)} queries x {len(lock['profiles'])} profiles, {len(failures)} failures")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=FIXTURES / "evaluation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", action="store_true", help="Legacy flag; complete trace is already exported by default.")
    args = parser.parse_args()
    try:
        run(args.dataset, args.output, include_trace=args.trace)
    except SplitConflict as error:
        parser.exit(2, f"Leakage audit {error.status}: {error}\n")
