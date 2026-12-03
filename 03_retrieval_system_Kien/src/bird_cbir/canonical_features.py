"""Canonical identifiers and vector semantics from the MS07A source audit."""
from .similarity import GLCM_ORDER

MOCK_V2_FEATURE_VERSION = "mock-glcm-v2"


def declared_contract(feature_version: str) -> int | None:
    return {"mock-v1": 1, MOCK_V2_FEATURE_VERSION: 2}.get(feature_version)


# OpenCV calcHist selects H, S, V. C-order flatten makes V the fastest axis.
HSV_COORDINATES = tuple((h, s, v) for h in range(8) for s in range(4) for v in range(4))


def _uniform_codes():
    for code in range(256):
        rotated = ((code << 1) | (code >> 7)) & 255
        if (code ^ rotated).bit_count() <= 2:
            yield code


# In the upstream LUT, each uniform code gets a distinct increasing bin.
LBP_CODES = tuple(_uniform_codes())
_lbp_bins = dict(zip(LBP_CODES, range(len(LBP_CODES)), strict=True))
LBP_LUT = tuple(_lbp_bins.get(code, 58) for code in range(256))
HU_ORDER = tuple(f"hu{i}" for i in range(1, 8))

_ORDERS = {
    "hsv": tuple(f"h{h}_s{s}_v{v}" for h, s, v in HSV_COORDINATES),
    "lbp": tuple(f"u2_{code:03d}" for code in LBP_CODES) + ("non_uniform",),
    "hu": HU_ORDER,
    "glcm": GLCM_ORDER,
}

# Optional declarations use semantic fields rather than infer parameters from the values.
_PARAMETERS = {
    "hsv": {
        "bins": (8, 4, 4), "h_bins": 8, "s_bins": 4, "v_bins": 4,
        "channel_order": ("H", "S", "V"), "flatten_order": "C",
        "ranges": ((0, 180), (0, 256), (0, 256)), "bin_mapping": HSV_COORDINATES,
    },
    "lbp": {
        "p": 8, "r": 1, "neighbors_p": 8, "radius_r": 1,
        "method": "uniform", "neighbor_order": ("NW", "N", "NE", "E", "SE", "S", "SW", "W"),
        "non_uniform_bin": 58, "lut": LBP_LUT, "bin_mapping": LBP_LUT,
    },
    "hu": {"representation": "hu_signed_log", "log_base": 10, "zero_threshold": 1e-30},
    "glcm": {"levels": 32, "distances": (1, 2, 3), "angles_deg": (0, 45, 90, 135)},
}


def _matches(actual, expected) -> bool:
    if isinstance(expected, tuple):
        return isinstance(actual, tuple) and len(actual) == len(expected) and all(
            _matches(a, b) for a, b in zip(actual, expected, strict=True)
        )
    if type(expected) is int:
        # R=1.0 and JSON integer values share numeric semantics, unlike booleans.
        return type(actual) in (int, float) and actual == expected
    return type(actual) is type(expected) and actual == expected


def canonical_group_issues(name, entry):
    """Return canonical layout mismatches for one structurally parsed v2 group."""
    if entry.component_order != _ORDERS[name]:
        yield {"group": name, "field": "component_order", "code": "CANONICAL_ORDER_MISMATCH"}
    for key, expected in _PARAMETERS[name].items():
        if key in entry.definition and not _matches(entry.definition[key], expected):
            yield {"group": name, "field": key, "code": "CANONICAL_PARAMETER_MISMATCH"}


def canonical_spec_issues(spec):
    if spec.contract_version == 2:
        for name in _ORDERS:
            if name in spec.groups:
                yield from canonical_group_issues(name, spec.groups[name])
