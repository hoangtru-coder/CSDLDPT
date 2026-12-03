"""Module trích xuất 4 đặc trưng từ ảnh chim (mặc định 320x240) đúng theo báo cáo:
1. Color Histogram (HSV)
2. Texture Feature (LBP - Local Binary Patterns, P=8, R=1, uniform 59 bins)
3. Shape Feature (7 Hu Moments trên vùng mặt nạ đối tượng chim)
4. Texture Features (GLCM - 32 mức xám, khoảng cách 1,2,3; hướng 0°,45°,90°,135° -> vector 6 chiều)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence, Tuple
import cv2
import numpy as np

from .models import (
    BirdFeatures,
    GLCMFeature,
    HSVFeature,
    HuMomentsFeature,
    LBPFeature,
)


def _build_uniform_lbp_lut() -> np.ndarray:
    """Xây dựng bảng tra (LUT) 256 -> 59 bin cho Uniform LBP (P=8, R=1).

    Mẫu nhị phân 8-bit được gọi là uniform nếu số lần chuyển bit (0->1 hoặc 1->0)
    theo vòng tròn <= 2. Có đúng 58 mẫu uniform (bin 0..57) và toàn bộ mẫu
    non-uniform được gom vào bin thứ 58.
    """
    lut = np.full(256, 58, dtype=np.uint8)
    uniform_idx = 0
    for val in range(256):
        transitions = 0
        for bit in range(8):
            b1 = (val >> bit) & 1
            b2 = (val >> ((bit + 1) % 8)) & 1
            if b1 != b2:
                transitions += 1
        if transitions <= 2:
            lut[val] = uniform_idx
            uniform_idx += 1
    assert uniform_idx == 58
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Đọc ảnh BGR an toàn trên Windows (hỗ trợ đường dẫn Unicode)."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp ảnh: {path}")
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Không thể giải mã tệp ảnh: {path}")
    return img


class BirdFeatureExtractor:
    """Bộ trích xuất 4 đặc trưng đa phương tiện chuẩn hóa cho ảnh chim."""

    def __init__(
        self,
        hsv_bins: Tuple[int, int, int] = (8, 4, 4),
        lbp_neighbors_p: int = 8,
        lbp_radius_r: float = 1.0,
        glcm_levels: int = 32,
        glcm_distances: Sequence[int] = (1, 2, 3),
        glcm_angles_deg: Sequence[int] = (0, 45, 90, 135),
    ) -> None:
        self.hsv_bins = hsv_bins
        self.lbp_neighbors_p = lbp_neighbors_p
        self.lbp_radius_r = lbp_radius_r
        self.glcm_levels = int(glcm_levels)
        self.glcm_distances = tuple(int(d) for d in glcm_distances)
        self.glcm_angles_deg = tuple(int(a) for a in glcm_angles_deg)

        # Tiền tính các ma trận chỉ số phục vụ tính nhanh 6 thông số GLCM
        i_idx, j_idx = np.indices((self.glcm_levels, self.glcm_levels), dtype=np.float64)
        diff = i_idx - j_idx
        self._glcm_i_idx = i_idx
        self._glcm_j_idx = j_idx
        self._glcm_levels_vec = np.arange(self.glcm_levels, dtype=np.float64)
        self._glcm_abs_diff = np.abs(diff)
        self._glcm_sq_diff = diff ** 2
        self._glcm_inv_diff = 1.0 / (1.0 + self._glcm_sq_diff)

    # ------------------------------------------------------------------
    # Bước tiền xử lý nội bộ: loại bỏ dải viền đen padding & tách vùng chim
    # ------------------------------------------------------------------
    @staticmethod
    def crop_black_padding(
        img_bgr: np.ndarray, threshold: float = 2.5
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        """Loại bỏ dải viền đệm màu đen [0,0,0] do pad_to_square tạo ra.

        Quét từ 4 mép vào trong theo trung bình hàng/cột để không xóa nhầm lông
        chim màu đen nằm bên trong ảnh.
        Trả về: (ảnh đã cắt viền, (top, bottom, left, right)).
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        row_means = gray.mean(axis=1)
        col_means = gray.mean(axis=0)

        top = 0
        while top < h - 1 and row_means[top] <= threshold:
            top += 1

        bottom = h
        while bottom > top + 1 and row_means[bottom - 1] <= threshold:
            bottom -= 1

        left = 0
        while left < w - 1 and col_means[left] <= threshold:
            left += 1

        right = w
        while right > left + 1 and col_means[right - 1] <= threshold:
            right -= 1

        # An toàn nếu ảnh quá tối khiến vùng còn lại quá nhỏ
        if (bottom - top) < 16 or (right - left) < 16:
            return img_bgr, (0, h, 0, w)

        return img_bgr[top:bottom, left:right], (top, bottom, left, right)

    @staticmethod
    def segment_bird_mask(roi_bgr: np.ndarray) -> np.ndarray:
        """Tách mặt nạ nhị phân vùng đối tượng chim (255 = chim, 0 = nền).

        Kết hợp khoảng cách màu CIE-Lab so với viền nền (border background prior)
        cùng ngưỡng Otsu và phép biến đổi hình thái học để thu được hình dạng chim
        nằm ở trung tâm ảnh.
        """
        h, w = roi_bgr.shape[:2]
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Lấy mẫu màu nền từ viền ngoài 4 cạnh (mỗi cạnh rộng ~5% kích thước)
        bw = max(2, min(h, w) // 20)
        border_pixels = np.concatenate(
            [
                lab[:bw, :, :].reshape(-1, 3),
                lab[-bw:, :, :].reshape(-1, 3),
                lab[:, :bw, :].reshape(-1, 3),
                lab[:, -bw:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_median = np.median(border_pixels, axis=0)

        # Khoảng cách màu mỗi pixel tới màu nền trung vị
        dist_map = np.linalg.norm(lab - bg_median, axis=2)

        # Thêm ưu tiên vị trí trung tâm (do chim luôn nằm giữa khung hình)
        yy, xx = np.ogrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        norm_r2 = ((yy - cy) / (0.65 * h)) ** 2 + ((xx - cx) / (0.65 * w)) ** 2
        center_prior = np.exp(-0.5 * norm_r2).astype(np.float32)

        saliency = dist_map * (0.55 + 0.45 * center_prior)
        saliency_u8 = cv2.normalize(saliency, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        saliency_blur = cv2.GaussianBlur(saliency_u8, (5, 5), 0)

        _, mask = cv2.threshold(saliency_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Làm sạch nhiễu và lấp lỗ nhỏ bên trong thân chim
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Giữ thành phần liên thông lớn nhất ưu tiên gần trung tâm ảnh
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        best_mask = np.zeros((h, w), dtype=np.uint8)
        if num_labels > 1:
            best_score = -1.0
            best_label = 1
            for lbl in range(1, num_labels):
                area = float(stats[lbl, cv2.CC_STAT_AREA])
                cc_x, cc_y = centroids[lbl]
                dist_center = math.hypot((cc_x - cx) / max(w, 1), (cc_y - cy) / max(h, 1))
                score = area / (1.0 + 2.5 * dist_center)
                if score > best_score:
                    best_score = score
                    best_label = lbl
            best_mask[labels == best_label] = 255

        # Kiểm tra tính hợp lý về diện tích (chim thường chiếm 8%..95% khung ROI)
        fg_ratio = float(np.count_nonzero(best_mask)) / max(float(h * w), 1.0)
        if fg_ratio < 0.08 or fg_ratio > 0.95:
            best_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(
                best_mask,
                (w // 2, h // 2),
                (int(w * 0.40), int(h * 0.40)),
                0,
                0,
                360,
                255,
                -1,
            )

        return best_mask

    # ------------------------------------------------------------------
    # Đặc trưng 1: Color Histogram (HSV)
    # ------------------------------------------------------------------
    def extract_hsv(self, roi_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> HSVFeature:
        """Trích xuất Color Histogram 3D trong không gian HSV chuẩn hóa L1."""
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        h_bins, s_bins, v_bins = self.hsv_bins

        # Nếu mask hợp lệ (>= 5% diện tích ROI), trích xuất ưu tiên trên vùng chứa chim
        use_mask = mask
        if use_mask is not None and np.count_nonzero(use_mask) < 0.05 * roi_bgr.shape[0] * roi_bgr.shape[1]:
            use_mask = None

        hist = cv2.calcHist(
            [hsv],
            [0, 1, 2],
            use_mask,
            [h_bins, s_bins, v_bins],
            [0, 180, 0, 256, 0, 256],
        ).astype(np.float32)

        total = float(hist.sum())
        if total > 0:
            hist_norm = (hist / total).ravel()
        else:
            hist_norm = np.zeros(h_bins * s_bins * v_bins, dtype=np.float32)

        # Sắc độ chủ đạo (tâm của bin Hue có tần suất cộng dồn lớn nhất)
        hue_marginal = hist.sum(axis=(1, 2))
        dom_h_idx = int(np.argmax(hue_marginal)) if total > 0 else 0
        bin_width_h = 180.0 / float(h_bins)
        dominant_hue = (dom_h_idx + 0.5) * bin_width_h

        if use_mask is not None:
            valid_pixels = hsv[use_mask > 0]
        else:
            valid_pixels = hsv.reshape(-1, 3)

        mean_h = float(valid_pixels[:, 0].mean()) if valid_pixels.size else 0.0
        mean_s = float(valid_pixels[:, 1].mean()) if valid_pixels.size else 0.0
        mean_v = float(valid_pixels[:, 2].mean()) if valid_pixels.size else 0.0

        return HSVFeature(
            histogram=hist_norm,
            h_bins=h_bins,
            s_bins=s_bins,
            v_bins=v_bins,
            dominant_hue=round(dominant_hue, 4),
            mean_h=round(mean_h, 4),
            mean_s=round(mean_s, 4),
            mean_v=round(mean_v, 4),
            is_normalized=True,
        )

    # ------------------------------------------------------------------
    # Đặc trưng 2: Texture Feature (LBP)
    # ------------------------------------------------------------------
    def extract_lbp(self, roi_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> LBPFeature:
        """Trích xuất Texture Histogram bằng Uniform LBP (P=8, R=1 -> 59 bins).

        Công thức: LBP_{8,1} = sum_{p=0}^{7} s(g_p - g_c) * 2^p
        với s(x) = 1 nếu x >= 0, ngược lại 0.
        """
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if h < 3 or w < 3:
            zeros = np.zeros(59, dtype=np.float32)
            return LBPFeature(
                histogram=zeros,
                neighbors_p=self.lbp_neighbors_p,
                radius_r=self.lbp_radius_r,
                method="uniform",
                texture_entropy=0.0,
                texture_energy=0.0,
            )

        center = gray[1:-1, 1:-1]
        # 8 lân cận theo chiều kim đồng hồ xung quanh pixel trung tâm (R=1)
        neighbors = [
            gray[0:-2, 0:-2],  # p=0: top-left
            gray[0:-2, 1:-1],  # p=1: top
            gray[0:-2, 2:],    # p=2: top-right
            gray[1:-1, 2:],    # p=3: right
            gray[2:, 2:],      # p=4: bottom-right
            gray[2:, 1:-1],    # p=5: bottom
            gray[2:, 0:-2],    # p=6: bottom-left
            gray[1:-1, 0:-2],  # p=7: left
        ]

        lbp_code = np.zeros_like(center, dtype=np.uint8)
        for p, nb in enumerate(neighbors):
            lbp_code |= ((nb >= center).astype(np.uint8) << p)

        # Ánh xạ sang 59 mẫu uniform
        lbp_uniform = _UNIFORM_LBP_LUT[lbp_code]

        # Xử lý an toàn khi mask không hợp lệ (sai kích thước hoặc rỗng toàn 0 -> fallback toàn ROI)
        if mask is not None and mask.shape[:2] == gray.shape:
            inner_mask = mask[1:-1, 1:-1] > 0
            values = lbp_uniform[inner_mask] if np.any(inner_mask) else lbp_uniform.ravel()
        else:
            values = lbp_uniform.ravel()

        counts = np.bincount(values, minlength=59).astype(np.float32)
        total = float(counts.sum())
        hist_norm = (counts / total) if total > 0 else np.zeros(59, dtype=np.float32)

        # Tính Entropy và Energy của phân bố kết cấu lông
        nonzero = hist_norm[hist_norm > 0]
        entropy = float(-np.sum(nonzero * np.log2(nonzero))) if nonzero.size else 0.0
        energy = float(np.sum(hist_norm ** 2))

        return LBPFeature(
            histogram=hist_norm,
            neighbors_p=self.lbp_neighbors_p,
            radius_r=self.lbp_radius_r,
            method="uniform",
            texture_entropy=round(entropy, 6),
            texture_energy=round(energy, 6),
        )

    # ------------------------------------------------------------------
    # Đặc trưng 3: Shape Feature (7 Hu Moments)
    # ------------------------------------------------------------------
    def extract_hu_moments(self, bird_mask: np.ndarray) -> HuMomentsFeature:
        """Tính 7 Hu Moments theo FeatureSpec chính thức (đồng bộ MinhNVT61/BirdFeatureExtraction @ 0fa4c2a).

        - Chuyển mask về nhị phân 0/1: `binary = (bird_mask > 0).astype(np.uint8)`.
        - Tính moments: `cv2.moments(binary, binaryImage=True)` -> `cv2.HuMoments(moments)`.
        - Signed log transform: `-sign(h) * log10(|h|)` nếu `|h| > 1e-30`, ngược lại `0.0` (float32).
        """
        binary = (bird_mask > 0).astype(np.uint8)
        moments = cv2.moments(binary, binaryImage=True)
        raw_hu = cv2.HuMoments(moments).flatten().astype(np.float64)

        log_hu = np.zeros(7, dtype=np.float64)
        for i, val in enumerate(raw_hu):
            abs_v = abs(float(val))
            if abs_v > 1e-30:
                log_hu[i] = -math.copysign(1.0, val) * math.log10(abs_v)
            else:
                log_hu[i] = 0.0
        log_hu_f32 = log_hu.astype(np.float32)

        # Diện tích và tỷ lệ khung bao của đường bao chim lớn nhất
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(largest))
            _, _, cw, ch = cv2.boundingRect(largest)
            aspect_ratio = float(cw) / float(max(ch, 1))
        else:
            area = float(np.count_nonzero(binary))
            h, w = binary.shape
            aspect_ratio = float(w) / float(max(h, 1))

        return HuMomentsFeature(
            log_moments=log_hu_f32,
            raw_moments=raw_hu,
            contour_area=round(area, 2),
            aspect_ratio=round(aspect_ratio, 6),
        )

    # ------------------------------------------------------------------
    # Đặc trưng 4: Texture Features (GLCM - Gray-Level Co-occurrence Matrix)
    # ------------------------------------------------------------------
    @staticmethod
    def _glcm_offset(distance: int, angle_deg: int) -> Tuple[int, int]:
        """Trả về độ dịch (dr, dc) ứng với khoảng cách d và hướng góc."""
        angle_norm = angle_deg % 180
        if angle_norm == 0:
            return (0, distance)
        if angle_norm == 45:
            return (-distance, distance)
        if angle_norm == 90:
            return (distance, 0)
        if angle_norm == 135:
            return (distance, distance)
        rad = math.radians(angle_deg)
        return (int(round(-distance * math.sin(rad))), int(round(distance * math.cos(rad))))

    def extract_glcm(self, roi_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> GLCMFeature:
        """Trích xuất vector đặc trưng kết cấu GLCM gồm 6 chiều theo đúng báo cáo:

        - Chuyển ảnh sang mức xám và lượng tử hóa về 32 mức xám (0..31).
        - Tính ma trận đồng xuất hiện đối xứng & chuẩn hóa tại các khoảng cách
          d in {1, 2, 3} pixel theo 4 hướng 0°, 45°, 90°, 135° (tổng 12 ma trận).
        - Tính 6 thông số: Contrast, Dissimilarity, Homogeneity, ASM, Energy, Correlation
          trên từng ma trận GLCM, sau đó lấy trung bình thành vector 6 chiều.
        """
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        levels = self.glcm_levels
        quantized = np.clip((gray.astype(np.int32) * levels) // 256, 0, levels - 1)

        mask_bool = (mask > 0) if mask is not None else None

        contrasts = []
        dissimilarities = []
        homogeneities = []
        asms = []
        energies = []
        correlations = []

        for d in self.glcm_distances:
            for angle in self.glcm_angles_deg:
                dr, dc = self._glcm_offset(d, angle)
                if abs(dr) >= h or abs(dc) >= w:
                    continue

                if dr >= 0:
                    r_src = slice(0, h - dr)
                    r_dst = slice(dr, h)
                else:
                    r_src = slice(-dr, h)
                    r_dst = slice(0, h + dr)

                if dc >= 0:
                    c_src = slice(0, w - dc)
                    c_dst = slice(dc, w)
                else:
                    c_src = slice(-dc, w)
                    c_dst = slice(0, w + dc)

                src_patch = quantized[r_src, c_src]
                dst_patch = quantized[r_dst, c_dst]

                if mask_bool is not None:
                    valid_pairs = mask_bool[r_src, c_src] & mask_bool[r_dst, c_dst]
                    if np.any(valid_pairs):
                        p1 = src_patch[valid_pairs]
                        p2 = dst_patch[valid_pairs]
                    else:
                        p1 = src_patch.ravel()
                        p2 = dst_patch.ravel()
                else:
                    p1 = src_patch.ravel()
                    p2 = dst_patch.ravel()

                if p1.size == 0:
                    continue

                # Đếm tần suất cặp mức xám bằng bincount (tối ưu tốc độ)
                flat_idx = p1 * levels + p2
                mat = np.bincount(flat_idx, minlength=levels * levels).reshape(levels, levels).astype(np.float64)

                # Ma trận GLCM đối xứng và chuẩn hóa thành phân bố xác suất P(i, j)
                mat = mat + mat.T
                total = float(mat.sum())
                if total <= 0.0:
                    continue
                prob = mat / total

                contrast = float(np.sum(prob * self._glcm_sq_diff))
                dissimilarity = float(np.sum(prob * self._glcm_abs_diff))
                homogeneity = float(np.sum(prob * self._glcm_inv_diff))
                asm = float(np.sum(prob * prob))
                energy = float(math.sqrt(max(asm, 0.0)))

                px = prob.sum(axis=1)
                py = prob.sum(axis=0)
                mean_i = float(np.sum(self._glcm_levels_vec * px))
                mean_j = float(np.sum(self._glcm_levels_vec * py))
                var_i = float(np.sum(((self._glcm_levels_vec - mean_i) ** 2) * px))
                var_j = float(np.sum(((self._glcm_levels_vec - mean_j) ** 2) * py))
                std_prod = math.sqrt(max(var_i, 0.0) * max(var_j, 0.0))

                if std_prod > 1e-12:
                    corr = float(
                        np.sum(prob * (self._glcm_i_idx - mean_i) * (self._glcm_j_idx - mean_j)) / std_prod
                    )
                    corr = max(-1.0, min(1.0, corr))
                else:
                    corr = 1.0

                contrasts.append(max(0.0, contrast))
                dissimilarities.append(max(0.0, dissimilarity))
                homogeneities.append(max(0.0, min(1.0, homogeneity)))
                asms.append(max(0.0, min(1.0, asm)))
                energies.append(max(0.0, min(1.0, energy)))
                correlations.append(corr)

        if not contrasts:
            return GLCMFeature(
                contrast=0.0,
                dissimilarity=0.0,
                homogeneity=1.0,
                asm=1.0,
                energy=1.0,
                correlation=1.0,
                levels=self.glcm_levels,
                distances=self.glcm_distances,
                angles_deg=self.glcm_angles_deg,
            )

        return GLCMFeature(
            contrast=float(np.mean(contrasts)),
            dissimilarity=float(np.mean(dissimilarities)),
            homogeneity=float(np.mean(homogeneities)),
            asm=float(np.mean(asms)),
            energy=float(np.mean(energies)),
            correlation=float(np.mean(correlations)),
            levels=self.glcm_levels,
            distances=self.glcm_distances,
            angles_deg=self.glcm_angles_deg,
        )

    # ------------------------------------------------------------------
    # Hàm tổng hợp trích xuất đầy đủ 4 đặc trưng cho 1 ảnh
    # ------------------------------------------------------------------
    def extract_all(
        self,
        image_path: str | Path,
    ) -> Tuple[BirdFeatures, Tuple[int, int]]:
        """Trích xuất đầy đủ 4 đặc trưng (HSV, LBP, Hu Moments, GLCM) từ đường dẫn ảnh.

        Trả về: (BirdFeatures, (width, height)).
        """
        img_bgr = load_image_bgr(image_path)
        if img_bgr.ndim != 3 or img_bgr.shape[2] != 3:
            raise ValueError(f"Ảnh phải có đúng 3 kênh màu BGR, nhận được shape={img_bgr.shape}")
        height, width = img_bgr.shape[:2]

        roi_bgr, _ = self.crop_black_padding(img_bgr)
        bird_mask = self.segment_bird_mask(roi_bgr)

        hsv_feat = self.extract_hsv(roi_bgr, mask=bird_mask)
        lbp_feat = self.extract_lbp(roi_bgr, mask=bird_mask)
        hu_feat = self.extract_hu_moments(bird_mask)
        glcm_feat = self.extract_glcm(roi_bgr, mask=bird_mask)

        return (
            BirdFeatures(
                hsv=hsv_feat,
                lbp=lbp_feat,
                hu_moments=hu_feat,
                glcm=glcm_feat,
            ),
            (width, height),
        )
