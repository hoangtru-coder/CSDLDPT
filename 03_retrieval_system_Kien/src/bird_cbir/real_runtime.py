"""Pin the REAL artifacts and keep search separate from input and adapter checks."""
from dataclasses import dataclass
from types import MappingProxyType
from importlib import import_module, invalidate_caches
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sys

from .adapters.callable_extractor import CallableExtractor
from .adapters.sqlite_gallery import FEATURES, SQLiteGallery, sha256_file
from .canonical_features import HSV_COORDINATES, HU_ORDER, LBP_CODES
from .fusion import load_profiles, PROFILES_BY_CONTRACT
from .models import FeatureSpec, GroupSpec
from .real_inputs import csv_rows, index_unique
from .similarity import GLCM_ORDER, glcm_normalization
from .validators import spec_issue

SOURCE_MODULES = ("extractor", "feature_spec", "glcm_feature", "hsv_feature", "hu_feature", "lbp_feature", "mask_utils")
POLICIES = {"ellipse": "retain_and_flag", "degenerate": "reject_without_vector",
            "sparse_glcm": "masked_pairs_only_reject_if_none"}
ORDERS = {
    "hsv": tuple(f"h{h}_s{s}_v{v}" for h, s, v in HSV_COORDINATES),
    "lbp": tuple(f"u2_{code:03d}" for code in LBP_CODES) + ("non_uniform",),
    "hu": HU_ORDER, "glcm": GLCM_ORDER,
}
ENCODINGS = ("histogram_l1", "histogram_l1", "hu_signed_log", "glcm_raw")
_LAYOUTS = {"hsv": "H-S-V, V fastest", "lbp": "58 ascending uniform codes then nonuniform"}
_APPROVAL_FACTORY = object()


def strict_json(path):
    def pairs(items):
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"Duplicate JSON key in {path.name}")
        return result

    def constant(key):
        raise ValueError(f"Nonfinite JSON in {path.name}: {key}")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs, parse_constant=constant)


def parse_extractor_spec(data):
    if (data["kind"], data["contract_version"], data["dtype"], data["sqlite_dtype"]) != (
        "ExtractorFeatureSpec", 2, "float32", "<f4"
    ):
        raise ValueError("Extractor FeatureSpec has the wrong contract or dtype")
    declared = data["groups"]
    if tuple(declared) != tuple(ORDERS):
        raise ValueError("Extractor group order does not match Contract v2")
    groups = {}
    for (name, _, _, dimension), encoding in zip(FEATURES, ENCODINGS, strict=True):
        values = declared[name]
        if (values["dimension"], values["encoding"]) != (dimension, encoding):
            raise ValueError(f"Invalid layout for {name}")
        if name in _LAYOUTS and values["order"] != _LAYOUTS[name]:
            raise ValueError(f"Wrong component order for {name}")
        definition = {k: v for k, v in values.items() if k not in ("dimension", "encoding", "order")}
        if name in ("hu", "glcm") and tuple(str(v).lower() for v in values["order"]) != ORDERS[name]:
            raise ValueError(f"Wrong component order for {name}")
        if name == "glcm":
            definition["normalization"] = glcm_normalization()
        groups[name] = GroupSpec(dimension, encoding, ORDERS[name], definition)
    spec = FeatureSpec(feature_version=data["feature_version"], contract_version=2,
                       preprocessing={**data["preprocessing"], "decode": data["decode"]}, groups=groups)
    if spec_issue(spec):
        raise ValueError("Invalid Contract v2 FeatureSpec")
    return spec


def artifact_hashes(*, candidate, sqlite, gallery_manifest, extraction_manifest, profiles):
    paths = {"sqlite": sqlite, "gallery_manifest": gallery_manifest, "extraction_manifest": extraction_manifest,
             "profiles": profiles, "feature_spec": candidate / "FeatureSpec.json",
             "dependency_lock": candidate / "requirements-lock.txt"}
    paths.update({f"src/{name}.py": candidate / "src" / f"{name}.py" for name in SOURCE_MODULES})
    return {name: sha256_file(path) for name, path in paths.items()}


def check_approval(approval, hashes):
    if (not isinstance(approval, dict) or approval.get("status") != "APPROVED"
            or not isinstance(approval.get("approved_by"), str) or not approval["approved_by"].strip()
            or not isinstance(approval.get("decision_ref"), str) or not approval["decision_ref"].strip()
            or approval.get("policies") != POLICIES or approval.get("sha256") != hashes):
        raise ValueError("REAL approval is missing, incomplete, or references different artifacts")


def load_callable(candidate):
    src = (candidate / "src").resolve(strict=True)
    for name in SOURCE_MODULES:
        loaded = sys.modules.get(name)
        if loaded is not None and Path(getattr(loaded, "__file__", "") or "").resolve() != src / f"{name}.py":
            raise ValueError(f"Conflicting extractor module: {name}")
    pins = (candidate / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
    if platform.python_version() != "3.13.9" or any(
        version(name) != expected for name, expected in
        (line.strip().split("==") for line in pins if line.strip() and not line.lstrip().startswith("#"))
    ):
        raise ValueError("Extractor Python or dependency versions do not match the lock")
    sys.path.insert(0, str(src))
    try:
        invalidate_caches()
        return import_module("extractor").extract_image
    finally:
        sys.path.pop(0)


@dataclass(frozen=True)
class PreparedReal:
    repository: object
    extractor: CallableExtractor
    spec: FeatureSpec
    hashes: object


@dataclass(frozen=True, init=False)
class ApprovedReal:
    prepared: PreparedReal
    profiles: object

    def __init__(self, prepared, profiles, *, factory=None):
        if factory is not _APPROVAL_FACTORY:
            raise ValueError("Use load_approved_real to verify the approval receipt.")
        object.__setattr__(self, "prepared", prepared)
        object.__setattr__(self, "profiles", profiles)


def prepare_adapters(*, candidate, sqlite, gallery_manifest, extraction_manifest, profiles, expected_hashes):
    paths = dict(candidate=candidate, sqlite=sqlite, gallery_manifest=gallery_manifest,
                 extraction_manifest=extraction_manifest, profiles=profiles)
    hashes = artifact_hashes(**paths)
    if hashes != expected_hashes:
        raise ValueError("Adapter artifacts differ from the pinned hashes")
    source_spec = strict_json(candidate / "FeatureSpec.json")
    spec = parse_extractor_spec(source_spec)
    if source_spec["sqlite_sha256"] != hashes["sqlite"]:
        raise ValueError("SQLite SHA-256 differs from the FeatureSpec")
    records = index_unique(csv_rows(gallery_manifest), "image_id")
    gallery = SQLiteGallery(sqlite, hashes["sqlite"], records)
    extraction = strict_json(extraction_manifest)
    if (extraction["status"] != "COMPLETE" or extraction["feature_version"] != spec.feature_version
            or extraction["input_manifest_sha256"] != hashes["gallery_manifest"]
            or any(extraction[key] != gallery.image_count for key in ("expected", "discovered", "extracted"))):
        raise ValueError("Gallery extraction manifest does not match the pinned gallery and spec")
    metadata = index_unique(extraction["records"], "image_id")
    repository = gallery.bind(spec, f"sqlite-{hashes['sqlite']}", extraction_metadata=metadata)
    return PreparedReal(repository, CallableExtractor(load_callable(candidate), spec), spec, MappingProxyType(hashes))


def load_approved_real(*, approval, **paths):
    # Check the receipt before importing extractor code or constructing a search engine.
    hashes = artifact_hashes(**paths)
    check_approval(approval, hashes)
    prepared = prepare_adapters(**paths, expected_hashes=hashes)
    profiles = load_profiles(paths["profiles"], mode="REAL")
    if (profiles.feature_version != prepared.spec.feature_version or profiles.contract_version != 2
            or set(profiles.profiles) != {"B0_V2", "FUSION4_GLCM_V2"}):
        raise ValueError("REAL profiles do not match the approved snapshot")
    return ApprovedReal(prepared, profiles, factory=_APPROVAL_FACTORY)

