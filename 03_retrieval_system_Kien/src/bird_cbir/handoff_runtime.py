"""Bind the locked A01–A08 artifacts to the existing REAL engine."""
from dataclasses import replace
from importlib import import_module
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace, MappingProxyType

import cv2
import numpy as np
from PIL import Image

from .real_runtime import (
    ApprovedReal, PreparedReal, _APPROVAL_FACTORY, load_profiles,
    parse_extractor_spec, strict_json, sha256_file,
)
from .real_inputs import csv_rows, index_unique
from .adapters.callable_extractor import CallableExtractor
from .adapters.sqlite_gallery import SQLiteGallery


def load_handoff(config, config_path, media):
    root = (config_path.parent / config["handoff"]).resolve(strict=True)
    integration = root / "integration"
    lock_path = integration / "UPSTREAM_LOCK.json"
    if sha256_file(lock_path) != config["lock_sha256"]:
        raise ValueError("Khóa bàn giao không khớp SHA-256.")
    lock = strict_json(lock_path)
    hashes = lock["sha256"]
    for name, expected in hashes.items():
        if sha256_file(integration / name.replace(chr(92), "/")) != expected:
            raise ValueError(f"Artifact A01–A08 sai hash: {name}")
    manifest = media / "gallery_manifest.csv"
    if sha256_file(manifest) != hashes["data" + chr(92) + "gallery_manifest.csv"]:
        raise ValueError("Gallery manifest không khớp bộ bàn giao.")
    for name, expected in config["source_sha256"].items():
        if sha256_file(root / name) != expected:
            raise ValueError(f"Mã adapter sai hash: {name}")
    base_spec = parse_extractor_spec(strict_json(config_path.parent.parent / "extractor/FeatureSpec.json"))
    spec = replace(base_spec, feature_version=lock["version"], preprocessing={
        "source": "A01–A08", "decode": "JPEG/PNG to OpenCV BGR",
        "mask": "upstream shared ROI and mask",
        "glcm": "full ROI per empty offset",
    })
    profile_path = config_path.parent / config["profiles"]
    if sha256_file(profile_path) != config["profiles_sha256"]:
        raise ValueError("Profile sai hash.")
    profiles = load_profiles(profile_path, mode="REAL")
    if profiles.feature_version != spec.feature_version:
        raise ValueError("Profile không khớp FeatureSpec.")
    sqlite_hash = hashes["data" + chr(92) + "bird_database_candidate.db"]
    repository = SQLiteGallery(
        integration / "data/bird_database_candidate.db", sqlite_hash,
        index_unique(csv_rows(manifest), "image_id"),
    ).bind(spec, f"sqlite-{sqlite_hash}")
    sys.path.insert(0, str(root))
    try:
        extract = import_module("integration.src.feature_adapter").extract_query_features
    finally:
        sys.path.pop(0)

    def call(raw):
        meta = {"sha256": __import__("hashlib").sha256(raw).hexdigest(),
                "feature_version": spec.feature_version, "status": "INVALID", "reason": None}
        def invalid(reason):
            return SimpleNamespace(metadata={**meta, "reason": reason}, ok=False, vectors=None)
        try:
            with Image.open(BytesIO(raw)) as header:
                if header.format not in ("JPEG", "PNG") or getattr(header, "n_frames", 1) != 1:
                    return invalid("UNSUPPORTED_IMAGE")
                if header.width * header.height > 20_000_000:
                    return invalid("INPUT_PIXELS_LIMIT")
                if min(header.size) < 3:
                    return invalid("IMAGE_TOO_SMALL")
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error, Image.DecompressionBombError):
            return invalid("DECODE_FAILED")
        if image is None:
            return invalid("DECODE_FAILED")
        try:
            vectors = extract(image)
        except (ValueError, cv2.error):
            return invalid("FEATURE_INVALID")
        order = ("hsv", "lbp", "hu_moments", "glcm")
        return SimpleNamespace(metadata={**meta, "status": "OK", "decoded_shape": list(image.shape)},
                               ok=True, vectors=tuple(vectors[key] for key in order))

    prepared = PreparedReal(repository, CallableExtractor(call, spec), spec, MappingProxyType(hashes))
    return ApprovedReal(prepared, profiles, factory=_APPROVAL_FACTORY)
