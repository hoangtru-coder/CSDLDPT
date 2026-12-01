"""Các lớp dữ liệu (Data Models) cho thông tin loài, ảnh chim và 4 nhóm đặc trưng."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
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
class GLCMFeature:
    """Đặc trưng kết cấu GLCM gồm 6 chiều trung bình trên các khoảng cách & hướng."""

    contrast: float
    dissimilarity: float
    homogeneity: float
    asm: float
    energy: float
    correlation: float
    levels: int = 32
    distances: Tuple[int, ...] = (1, 2, 3)
    angles_deg: Tuple[int, ...] = (0, 45, 90, 135)

    def __post_init__(self) -> None:
        self.distances = tuple(int(d) for d in self.distances)
        self.angles_deg = tuple(int(a) for a in self.angles_deg)
        if self.levels <= 0:
            raise ValueError(f"Số mức xám GLCM phải > 0, nhận được: {self.levels}")
        if not self.distances:
            raise ValueError("Danh sách khoảng cách GLCM không được rỗng.")
        if not self.angles_deg:
            raise ValueError("Danh sách góc hướng GLCM không được rỗng.")

        vals = (
            self.contrast,
            self.dissimilarity,
            self.homogeneity,
            self.asm,
            self.energy,
            self.correlation,
        )
        if not all(np.isfinite(v) for v in vals):
            raise ValueError("Vector đặc trưng GLCM chứa giá trị NaN hoặc Inf.")
        if self.contrast < 0 or self.dissimilarity < 0 or self.homogeneity < 0 or self.asm < 0 or self.energy < 0:
            raise ValueError("Các thông số contrast, dissimilarity, homogeneity, asm, energy phải >= 0.")
        if self.correlation < -1.0001 or self.correlation > 1.0001:
            raise ValueError(f"correlation phải nằm trong [-1, 1], nhận được: {self.correlation}")

    @property
    def vector(self) -> np.ndarray:
        """Trả về vector đặc trưng GLCM 6 chiều float32."""
        return np.array(
            [
                self.contrast,
                self.dissimilarity,
                self.homogeneity,
                self.asm,
                self.energy,
                self.correlation,
            ],
            dtype=np.float32,
        )

    @property
    def vector_dim(self) -> int:
        return 6


@dataclass
class BirdFeatures:
    hsv: HSVFeature
    lbp: LBPFeature
    hu_moments: HuMomentsFeature
    glcm: GLCMFeature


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
    width: int = 320
    height: int = 240
    file_format: str = "jpg"
    file_size_bytes: Optional[int] = None
    orientation: str = "right"
    source_dataset: str = "CUB-200-2011"
    source_url: str = "https://data.caltech.edu/records/65de6-vp158"
    license_status: str = "Noncommercial research/education; individual image rights retained"
    duplicate_group_id: Optional[str] = None
    created_at: Optional[str] = None
