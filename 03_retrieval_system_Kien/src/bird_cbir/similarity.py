"""Distance and score functions on prepared feature vectors."""
from math import fsum, isclose, isfinite

from .models import MetricId, Vector

HISTOGRAM_TOLERANCE = 1e-6
ROUNDING_TOLERANCE = 1e-12
GLCM_METRIC = "glcm_weighted_l1_range"
GLCM_ENCODING = "glcm_raw"
GLCM_ORDER = ("contrast", "dissimilarity", "homogeneity", "asm", "energy", "correlation")
GLCM_BOUNDS = ((0, 961), (0, 31), (1 / 962, 1), (1 / 1024, 1), (1 / 32, 1), (-1, 1))
GLCM_WEIGHTS = (1, 1, 1, .5, .5, 1)
GLCM_TOLERANCE = 1e-6


def glcm_normalization() -> dict:
    return {
        "normalizer": "theoretical_range_v1", "bounds": GLCM_BOUNDS, "weights": GLCM_WEIGHTS,
        "absolute_tolerance": GLCM_TOLERANCE, "levels": 32,
    }


class FeatureError(ValueError):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


def finite_number(value) -> float:
    if type(value) not in (int, float):
        raise FeatureError("INVALID_TYPE")
    try:
        number = float(value)
    except OverflowError as error:
        raise FeatureError("NON_FINITE") from error
    if not isfinite(number):
        raise FeatureError("NON_FINITE")
    return number


def finite_vector(values, dimension: int | None = None) -> Vector:
    if not isinstance(values, (tuple, list)):
        raise FeatureError("INVALID_TYPE")
    if not values:
        raise FeatureError("EMPTY_VECTOR")
    if dimension is not None and len(values) != dimension:
        raise FeatureError("DIMENSION_MISMATCH")
    return tuple(finite_number(value) for value in values)


def prepare_histogram(vector, encoding: str) -> Vector:
    values = finite_vector(vector)
    maximum = max(values)
    if min(values) < 0 or maximum == 0:
        raise FeatureError("INVALID_HISTOGRAM")
    if encoding == "histogram_counts":
        scaled = tuple(value / maximum for value in values)
        total = fsum(scaled)
        return tuple(value / total for value in scaled)
    if encoding == "histogram_l1":
        if maximum > 1 + HISTOGRAM_TOLERANCE:
            raise FeatureError("INVALID_HISTOGRAM")
        total = fsum(values)
        if not isclose(total, 1, rel_tol=0, abs_tol=HISTOGRAM_TOLERANCE):
            raise FeatureError("INVALID_HISTOGRAM")
        return tuple(value / total for value in values)
    raise FeatureError("INVALID_ENCODING")


def valid_glcm_normalization(value) -> bool:
    if value != glcm_normalization():
        return False
    # Equality alone treats booleans as integers in Python.
    if type(value["levels"]) is not int:
        return False
    numbers = (value["absolute_tolerance"], *value["weights"],
               *(bound for pair in value["bounds"] for bound in pair))
    return all(type(number) in (int, float) for number in numbers)


def prepare_glcm(vector) -> Vector:
    values = finite_vector(vector, len(GLCM_ORDER))
    prepared = []
    for value, (low, high) in zip(values, GLCM_BOUNDS, strict=True):
        if not low - GLCM_TOLERANCE <= value <= high + GLCM_TOLERANCE:
            raise FeatureError("INVALID_GLCM_RANGE")
        prepared.append((min(high, max(low, value)) - low) / (high - low))
    return tuple(prepared)


def _prepared_histogram(vector: Vector) -> None:
    if min(vector) < 0 or max(vector) > 1:
        raise FeatureError("INVALID_HISTOGRAM")
    if not isclose(fsum(vector), 1, rel_tol=0, abs_tol=ROUNDING_TOLERANCE):
        raise FeatureError("INVALID_HISTOGRAM")


def distance(metric: MetricId, a: Vector, b: Vector) -> float:
    left = finite_vector(a)
    right = finite_vector(b, len(left))
    if metric == "hist_l1":
        _prepared_histogram(left)
        _prepared_histogram(right)
    elif metric == GLCM_METRIC:
        if len(left) != len(GLCM_ORDER):
            raise FeatureError("DIMENSION_MISMATCH")
        if min(left + right) < 0 or max(left + right) > 1:
            raise FeatureError("INVALID_GLCM_RANGE")
        return fsum(w * abs(x - y) for w, x, y in zip(GLCM_WEIGHTS, left, right, strict=True)) / fsum(GLCM_WEIGHTS)
    elif metric == "hu_l1":
        if len(left) != 7:
            raise FeatureError("DIMENSION_MISMATCH")
    elif metric == "ratio_abs":
        if len(left) != 1:
            raise FeatureError("DIMENSION_MISMATCH")
        if min(left + right) < 0:
            raise FeatureError("INVALID_RATIO")
    else:
        raise FeatureError("INVALID_METRIC")

    try:
        result = fsum(abs(x - y) for x, y in zip(left, right, strict=True))
    except OverflowError as error:
        raise FeatureError("NUMERIC_ERROR") from error
    if not isfinite(result):
        raise FeatureError("NUMERIC_ERROR")
    if metric == "hist_l1" and result > 2:
        if result > 2 + 2 * ROUNDING_TOLERANCE:
            raise FeatureError("NUMERIC_ERROR")
        return 2.0
    return result


def to_score(metric: MetricId, d: float, tau: float | None = None) -> float:
    d = finite_number(d)
    if d < 0:
        raise FeatureError("INVALID_DISTANCE")
    if metric == "hist_l1":
        if tau is not None:
            raise FeatureError("INVALID_TAU")
        score = 1 - d / 2
        if score < -ROUNDING_TOLERANCE:
            raise FeatureError("NUMERIC_ERROR")
        return max(0.0, score)
    if metric == GLCM_METRIC:
        if tau is not None:
            raise FeatureError("INVALID_TAU")
        if d > 1 + ROUNDING_TOLERANCE:
            raise FeatureError("NUMERIC_ERROR")
        return max(0.0, 1 - d)
    if metric not in ("hu_l1", "ratio_abs"):
        raise FeatureError("INVALID_METRIC")
    try:
        tau = finite_number(tau)
    except FeatureError as error:
        raise FeatureError("INVALID_TAU") from error
    if tau <= 0:
        raise FeatureError("INVALID_TAU")
    if d > tau:
        # Algebraically equivalent, avoids overflow in d / tau.
        ratio = tau / d
        return ratio / (1 + ratio)
    return 1 / (1 + d / tau)
