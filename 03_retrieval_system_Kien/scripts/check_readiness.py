"""Validate samples exported by repository and extractor owners."""
import argparse
import json
from pathlib import Path

from bird_cbir.readiness import inspect_samples
from run_evaluation import strict_read

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("schema", "gallery", "query", "extractor-spec", "media-root"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--profile", default="B0", help="Profile policy to check: B0, FUSION3 or FUSION4.")
    args = parser.parse_args()
    try:
        result = inspect_samples(*map(strict_read, (args.schema, args.gallery, args.query, args.extractor_spec)),
                                 args.media_root, profile=args.profile)
    except (OSError, ValueError) as error:
        result = {"mode": "UNVERIFIED", "status": "CONTRACT_SAMPLE_FAIL", "issues": [str(error)]}
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    raise SystemExit(result["status"] != "CONTRACT_SAMPLE_PASS")
