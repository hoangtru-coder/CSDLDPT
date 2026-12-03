"""Audit every gallery/query pair without consulting retrieval scores."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def fingerprint(img):
    small = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    coeff = cv2.dct(small.astype(np.float32))[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(coeff > np.median(coeff)).tobytes(), "big")


def variants(path):
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot decode {path}")
    h, w = img.shape
    crop = img[h//10:h-h//10, w//10:w-w//10]
    return tuple(fingerprint(a) for frame in (img, crop) for a in (frame, frame[:, ::-1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path)
    parser.add_argument("originals", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    exact_fields = ("original_image_id", "original_sha256", "processed_sha256",
                    "processed_pixel_sha256", "duplicate_group_id")
    sets = {}
    for side in ("gallery", "query"):
        with (args.media / f"{side}_manifest.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for row in rows:
            image = args.media / row["image_path"]
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["processed_sha256"]:
                raise ValueError(f"Changed media {image}")
            row["processed_hashes"] = variants(image)
            original = args.originals / row["original_rel_path"]
            if original.is_file() and hashlib.sha256(original.read_bytes()).hexdigest() == row["original_sha256"]:
                row["original_hashes"] = variants(original)
        sets[side] = rows
    candidates, exact = [], []
    for q in sets["query"]:
        for g in sets["gallery"]:
            pair = dict(query=q["image_path"], gallery=g["image_path"])
            for field in exact_fields:
                if q[field] and q[field] == g[field]:
                    exact.append({**pair, "field": field})
            for field in ("processed_hashes", "original_hashes"):
                if field not in q or field not in g:
                    continue
                d = min((a ^ b).bit_count() for a in q[field] for b in g[field])
                if d <= 6:
                    candidates.append({**pair, "source": field, "distance": d})
    report = dict(method="63-bit DCT pHash full and center crop, both orientations; threshold 6",
                  gallery=len(sets["gallery"]), queries=len(sets["query"]),
                  missing_group=sum(not r["duplicate_group_id"] for rows in sets.values() for r in rows),
                  original_bytes_verified={k: sum("original_hashes" in r for r in rows) for k, rows in sets.items()},
                  exact=exact, candidates=candidates)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({**report, "candidates": len(candidates)})


if __name__ == "__main__":
    main()
