"""Bridge a pinned byte-based extractor to the decoder and extractor ports."""
import json
from hashlib import sha256
from math import isfinite

from ..models import DecodedImage, FeatureState, FeatureValue, GROUPS_V2, Problem, QueryFeatures


class CallableExtractor:
    """Carry one extraction through QueryInput so decoding and extraction happen once."""

    def __init__(self, call, spec):
        self._call = call
        self._spec = spec

    @staticmethod
    def _problem(code, reason, *, metadata=None):
        fields = {"details": {**(metadata or {}), "reason": reason}, "contract_version": 2}
        if code == "INVALID_IMAGE":
            return Problem("REAL", "INVALID_IMAGE", "Ảnh truy vấn không hợp lệ.", **fields)
        if code == "UNSUPPORTED_IMAGE":
            return Problem("REAL", "UNSUPPORTED_IMAGE", "Kiểu ảnh truy vấn không được hỗ trợ.", **fields)
        if code == "VERSION_MISMATCH":
            return Problem("REAL", "VERSION_MISMATCH", "Đặc tả extractor không khớp.", **fields)
        return Problem("REAL", "EXTRACTION_FAILED", "Không tạo được đặc trưng từ ảnh truy vấn.", **fields)

    def decode(self, payload):
        try:
            output = self._call(payload)
            meta = json.loads(json.dumps(output.metadata, allow_nan=False))
            if meta["sha256"] != sha256(payload).hexdigest() or meta["feature_version"] != self._spec.feature_version:
                return self._problem("EXTRACTION_FAILED", "EXTRACTOR_PROVENANCE_MISMATCH")
            if not output.ok:
                reason = meta["reason"]
                code = {"UNSUPPORTED_IMAGE": "UNSUPPORTED_IMAGE", "DECODE_FAILED": "INVALID_IMAGE",
                        "INPUT_BYTES_LIMIT": "INVALID_IMAGE", "INPUT_PIXELS_LIMIT": "INVALID_IMAGE",
                        "IMAGE_TOO_SMALL": "INVALID_IMAGE"}.get(reason, "EXTRACTION_FAILED")
                return self._problem(code, reason, metadata=meta)
            height, width, channels = meta["decoded_shape"]
            if channels != 3 or meta["status"] != "OK" or meta["reason"] is not None:
                return self._problem("EXTRACTION_FAILED", "INVALID_EXTRACTOR_OUTPUT")
            fmt = "JPEG" if payload.startswith(b"\xff\xd8") else "PNG" if payload.startswith(b"\x89PNG\r\n\x1a\n") else None
            if fmt is None:
                return self._problem("UNSUPPORTED_IMAGE", "UNSUPPORTED_IMAGE")
            return DecodedImage((meta, output.vectors), fmt, width, height)
        except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError):
            return self._problem("EXTRACTION_FAILED", "INVALID_EXTRACTOR_OUTPUT")

    def extract(self, query, spec):
        if spec != self._spec:
            return self._problem("VERSION_MISMATCH", "SPEC_MISMATCH")
        try:
            meta, vectors = query.decoded_image.image
            if meta["sha256"] != query.content_sha256:
                return self._problem("EXTRACTION_FAILED", "QUERY_HASH_MISMATCH")
            groups = {}
            for group, vector in zip(GROUPS_V2, vectors, strict=True):
                values = tuple(map(float, vector))
                if len(values) != spec.groups[group].dimension or not all(map(isfinite, values)):
                    return self._problem("EXTRACTION_FAILED", "INVALID_VECTOR")
                groups[group] = FeatureValue(FeatureState.OK, values)
        except (TypeError, ValueError, AttributeError, KeyError, OverflowError):
            return self._problem("EXTRACTION_FAILED", "INVALID_EXTRACTOR_OUTPUT")
        return QueryFeatures(query_id=query.query_id, source_image_id=query.source_image_id,
                             image_uri=query.image_uri, content_sha256=query.content_sha256,
                             preprocessed_uri=None, metadata=meta, groups=groups,
                             feature_version=spec.feature_version, contract_version=2)
