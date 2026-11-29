"""Các lớp dữ liệu (Data Models) cho thông tin loài, ảnh chim và 4 nhóm đặc trưng."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class SpeciesRecord:
    species_name: str
    species_code: Optional[str] = None
    cub_class_id: Optional[int] = None
    description: Optional[str] = None
    species_id: Optional[int] = None


@dataclass
class HSVFeature:
    histogram: np.ndarray        # Vector float32 đã chuẩn hóa (h_bins * s_bins * v_bins)
    h_bins: int = 8
    s_bins: int = 4
    v_bins: int = 4
    dominant_hue: float = 0.0
    mean_h: float = 0.0
    mean_s: float = 0.0
    mean_v: float = 0.0
    is_normalized: bool = True

    def __post_init__(self) -> None:
        self.histogram = np.asarray(self.histogram, dtype=np.float32).ravel()
        expected_dim = self.h_bins * self.s_bins * self.v_bins
        if self.histogram.size != expected_dim:
            raise ValueError(
                f"Kích thước histogram HSV ({self.histogram.size}) không khớp "
                f"{self.h_bins}x{self.s_bins}x{self.v_bins}={expected_dim}."
            )
        if not np.all(np.isfinite(self.histogram)):
            raise ValueError("Vector đặc trưng HSV chứa giá trị NaN hoặc Inf.")

    @property
    def vector_dim(self) -> int:
        return int(self.histogram.size)


@dataclass
class LBPFeature:
    histogram: np.ndarray        # Vector float32 chuẩn hóa (mặc định 59 bins uniform)
    neighbors_p: int = 8
    radius_r: float = 1.0
    method: str = "uniform"
    texture_entropy: float = 0.0
    texture_energy: float = 0.0

    def __post_init__(self) -> None:
        self.histogram = np.asarray(self.histogram, dtype=np.float32).ravel()
        if self.histogram.size == 0:
            raise ValueError("Vector đặc trưng LBP không được rỗng.")
        if not np.all(np.isfinite(self.histogram)):
            raise ValueError("Vector đặc trưng LBP chứa giá trị NaN hoặc Inf.")

    @property
    def vector_dim(self) -> int:
        return int(self.histogram.size)


@dataclass
class HuMomentsFeature:
    log_moments: np.ndarray      # 7 giá trị Hu Moments sau log-transform
    raw_moments: np.ndarray      # 7 giá trị Hu Moments nguyên bản
    contour_area: float = 0.0
    aspect_ratio: float = 1.0

    def __post_init__(self) -> None:
        self.log_moments = np.asarray(self.log_moments, dtype=np.float32).ravel()
        self.raw_moments = np.asarray(self.raw_moments, dtype=np.float64).ravel()
        if self.log_moments.size != 7 or self.raw_moments.size != 7:
            raise ValueError("Hu Moments phải gồm đúng 7 giá trị (hu1..hu7).")
        if not np.all(np.isfinite(self.log_moments)) or not np.all(np.isfinite(self.raw_moments)):
            raise ValueError("Vector Hu Moments chứa giá trị NaN hoặc Inf.")


@dataclass
class MorphologyFeature:
    beak_length: float
    head_length: float
    beak_head_ratio: float
    tail_body_ratio: Optional[float] = None
    body_aspect_ratio: Optional[float] = None
    estimation_method: str = "cub_keypoints"

    def __post_init__(self) -> None:
        if self.head_length <= 0 or not np.isfinite(self.head_length):
            raise ValueError(f"head_length phải > 0, nhận được: {self.head_length}")
        if self.beak_length < 0 or not np.isfinite(self.beak_length):
            raise ValueError(f"beak_length phải >= 0, nhận được: {self.beak_length}")
        if self.beak_head_ratio < 0 or not np.isfinite(self.beak_head_ratio):
            raise ValueError(f"beak_head_ratio phải >= 0, nhận được: {self.beak_head_ratio}")
        if self.estimation_method not in ("cub_keypoints", "contour_heuristic", "manual"):
            raise ValueError(f"estimation_method không hợp lệ: {self.estimation_method}")


@dataclass
class BirdFeatures:
    hsv: HSVFeature
    lbp: LBPFeature
    hu_moments: HuMomentsFeature
    morphology: MorphologyFeature


@dataclass
class BirdImageRecord:
    file_name: str
    image_path: str
    species_name: str
    features: BirdFeatures
    image_id: Optional[int] = None
    species_id: Optional[int] = None
    species_code: Optional[str] = None
    cub_class_id: Optional[int] = None
    cub_image_id: Optional[int] = None
    original_rel_path: Optional[str] = None
    width: int = 256
    height: int = 256
    file_format: str = "jpg"
    file_size_bytes: Optional[int] = None
    orientation: str = "right"
    created_at: Optional[str] = None
