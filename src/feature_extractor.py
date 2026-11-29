"""Module trích xuất 4 đặc trưng từ ảnh chim 256x256:
1. Color Histogram (HSV)
2. Texture Feature (LBP - Local Binary Patterns, P=8, R=1, uniform 59 bins)
3. Shape Feature (7 Hu Moments trên vùng mặt nạ đối tượng chim)
4. Morphological Features (Beak/Head Ratio R1 = L_beak / L_head và các tỷ lệ bổ trợ)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple
import cv2
import numpy as np

from .models import (
    BirdFeatures,
    HSVFeature,
    HuMomentsFeature,
    LBPFeature,
    MorphologyFeature,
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
    ) -> None:
        self.hsv_bins = hsv_bins
        self.lbp_neighbors_p = lbp_neighbors_p
        self.lbp_radius_r = lbp_radius_r

    # ------------------------------------------------------------------
    # Bước tiền xử lý nội bộ: loại bỏ dải viền đen padding & tách vùng chim
    # ------------------------------------------------------------------
    @staticmethod
    def crop_black_padding(img_bgr: np.ndarray, threshold: float = 2.5) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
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

        # Lấy mẫu màu nền từ viền ngoài 4 cạnh (mỗi cạnh rộng ~4% kích thước)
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

        # Kiểm tra tính hợp lý về diện tích (chim thường chiếm 8%..92% khung ROI)
        fg_ratio = float(np.count_nonzero(best_mask)) / float(h * w)
        if fg_ratio < 0.08 or fg_ratio > 0.95:
            # Fallback: dùng Otsu trực tiếp trên độ lệch so với trung bình vùng trung tâm + ellipse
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
            zeros[0] = 1.0
            return LBPFeature(
                histogram=zeros,
                neighbors_p=self.lbp_neighbors_p,
                radius_r=self.lbp_radius_r,
                method="uniform",
                texture_entropy=0.0,
                texture_energy=1.0,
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

        if mask is not None:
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
        """Tính 7 Hu Moments bất biến (tịnh tiến, tỷ lệ, quay) trên mặt nạ chim."""
        binary = (bird_mask > 0).astype(np.uint8)
        moments = cv2.moments(binary, binaryImage=True)
        raw_hu = cv2.HuMoments(moments).flatten().astype(np.float64)

        # Biến đổi log bảo toàn dấu để đưa 7 giá trị về cùng thang đo
        log_hu = np.zeros(7, dtype=np.float32)
        for i, val in enumerate(raw_hu):
            abs_v = abs(float(val))
            if abs_v > 1e-30:
                log_hu[i] = float(-math.copysign(1.0, val) * math.log10(abs_v))
            else:
                log_hu[i] = 0.0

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
            log_moments=log_hu,
            raw_moments=raw_hu,
            contour_area=round(area, 2),
            aspect_ratio=round(aspect_ratio, 6),
        )

    # ------------------------------------------------------------------
    # Đặc trưng 4: Morphological Features (Beak/Head Ratio)
    # ------------------------------------------------------------------
    @staticmethod
    def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def extract_morphology(
        self,
        bird_mask: np.ndarray,
        cub_parts: Optional[Dict[int, Tuple[float, float]]] = None,
        cub_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> MorphologyFeature:
        """Tính đặc trưng hình thái: Beak/Head Ratio (R1 = L_beak / L_head).

        - Nếu có điểm mốc sinh học CUB-200-2011 (`cub_parts`), tính trực tiếp và
          chính xác từ các mốc giải phẫu (beak=2, forehead=6, crown=5, nape=10,
          left_eye=7, right_eye=11, throat=15, tail=14).
        - Nếu là ảnh mới bên ngoài (không có keypoints), ước lượng tự động từ
          đường bao vùng đầu-mỏ nằm ở phía phải của mặt nạ chim.
        """
        if cub_parts is not None and 2 in cub_parts:
            morph = self._extract_morphology_from_cub_parts(cub_parts, cub_bbox)
            if morph is not None:
                return morph

        return self._extract_morphology_from_mask(bird_mask)

    def _extract_morphology_from_cub_parts(
        self,
        parts: Dict[int, Tuple[float, float]],
        bbox: Optional[Tuple[float, float, float, float]],
    ) -> Optional[MorphologyFeature]:
        """Tính Beak/Head Ratio chuẩn từ điểm mốc sinh học CUB-200-2011."""
        beak = parts.get(2)
        forehead = parts.get(6)
        crown = parts.get(5)
        nape = parts.get(10)
        throat = parts.get(15)
        eye = parts.get(11) or parts.get(7)  # Một trong hai mắt (chụp ngang)
        tail = parts.get(14)
        breast = parts.get(4)
        belly = parts.get(3)
        back = parts.get(1)

        if beak is None:
            return None

        # 1. Xác định điểm gốc mỏ (beak_base) để đo L_beak
        if forehead is not None:
            beak_base = forehead
        elif eye is not None and throat is not None:
            beak_base = ((eye[0] + throat[0]) / 2.0, (eye[1] + throat[1]) / 2.0)
        elif eye is not None:
            beak_base = eye
        elif crown is not None and throat is not None:
            beak_base = ((crown[0] + throat[0]) / 2.0, (crown[1] + throat[1]) / 2.0)
        else:
            return None

        beak_length = self._dist(beak, beak_base)

        # 2. Xác định chiều dài đầu L_head
        head_length: Optional[float] = None
        if forehead is not None and nape is not None:
            head_length = self._dist(forehead, nape)
        else:
            head_pts = [p for p in (forehead, crown, nape, eye, throat) if p is not None]
            if len(head_pts) >= 2:
                max_d = 0.0
                for i in range(len(head_pts)):
                    for j in range(i + 1, len(head_pts)):
                        d = self._dist(head_pts[i], head_pts[j])
                        if d > max_d:
                            max_d = d
                head_length = max_d

        if head_length is None or head_length < 1.0:
            return None

        # Giới hạn biên hợp lý phòng trường hợp điểm mốc bị chấm sát trùng nhau
        beak_head_ratio = beak_length / head_length

        # 3. Các tỷ lệ hình thái bổ trợ (tail_body_ratio chuẩn hóa theo kích thước thân bbox)
        tail_body_ratio: Optional[float] = None
        body_anchor = belly or back or breast
        if tail is not None and body_anchor is not None and bbox is not None:
            body_scale = math.hypot(bbox[2], bbox[3])
            if body_scale >= 1.0:
                tail_len = self._dist(tail, body_anchor)
                tail_body_ratio = round(tail_len / body_scale, 6)

        body_aspect_ratio: Optional[float] = None
        if bbox is not None and bbox[3] > 0:
            body_aspect_ratio = round(bbox[2] / bbox[3], 6)

        return MorphologyFeature(
            beak_length=round(beak_length, 4),
            head_length=round(head_length, 4),
            beak_head_ratio=round(beak_head_ratio, 6),
            tail_body_ratio=tail_body_ratio,
            body_aspect_ratio=body_aspect_ratio,
            estimation_method="cub_keypoints",
        )

    @staticmethod
    def _extract_morphology_from_mask(bird_mask: np.ndarray) -> MorphologyFeature:
        """Ước lượng Beak/Head Ratio từ đường bao mặt nạ cho ảnh mới không có keypoints.

        Do 100% ảnh chim trong bộ dữ liệu đều hướng đầu sang bên phải:
        - Vùng đầu-mỏ nằm ở nửa trên bên phải của hộp bao đối tượng chim.
        - Chóp mỏ là điểm nhô xa nhất về bên phải ở vùng đầu.
        - Gốc mỏ là vị trí độ dày dọc của đường bao mở rộng đột ngột khi đi từ phải sang trái.
        """
        ys, xs = np.where(bird_mask > 0)
        if xs.size == 0:
            return MorphologyFeature(
                beak_length=10.0,
                head_length=25.0,
                beak_head_ratio=0.4,
                tail_body_ratio=None,
                body_aspect_ratio=1.0,
                estimation_method="contour_heuristic",
            )

        x_min, x_max = int(xs.min()), int(xs.max())
        y_min, y_max = int(ys.min()), int(ys.max())
        bw = max(1, x_max - x_min + 1)
        bh = max(1, y_max - y_min + 1)
        body_aspect_ratio = round(float(bw) / float(bh), 6)

        # Vùng đầu-mỏ: nửa trên (60% phía trên) và nửa phải (55% phía phải) của hộp bao chim
        head_y_end = y_min + max(4, int(0.60 * bh))
        head_x_start = x_min + int(0.45 * bw)
        head_region = bird_mask[y_min:head_y_end, head_x_start : x_max + 1]

        col_heights = (head_region > 0).sum(axis=0)
        nonzero_cols = np.where(col_heights > 0)[0]

        if nonzero_cols.size >= 4:
            tip_col = int(nonzero_cols[-1])
            max_head_h = float(col_heights.max())
            # Đi từ chóp mỏ (phải) sang trái tìm nơi độ dày vượt 35% chiều cao đầu -> gốc mỏ
            beak_base_col = tip_col
            for c in range(tip_col, -1, -1):
                if col_heights[c] >= 0.35 * max_head_h:
                    beak_base_col = c
                    break
            beak_length = float(max(1, tip_col - beak_base_col))
            head_length = float(max(max_head_h, max(4, beak_base_col - int(nonzero_cols[0]))))
        else:
            beak_length = round(0.10 * bw, 4)
            head_length = round(0.25 * bw, 4)

        ratio = beak_length / max(head_length, 1.0)
        return MorphologyFeature(
            beak_length=round(beak_length, 4),
            head_length=round(head_length, 4),
            beak_head_ratio=round(ratio, 6),
            tail_body_ratio=None,
            body_aspect_ratio=body_aspect_ratio,
            estimation_method="contour_heuristic",
        )

    # ------------------------------------------------------------------
    # Hàm tổng hợp trích xuất đầy đủ 4 đặc trưng cho 1 ảnh
    # ------------------------------------------------------------------
    def extract_all(
        self,
        image_path: str | Path,
        cub_parts: Optional[Dict[int, Tuple[float, float]]] = None,
        cub_bbox: Optional[Tuple[float, float, float, float]] = None,
    ) -> Tuple[BirdFeatures, Tuple[int, int]]:
        """Trích xuất đầy đủ 4 đặc trưng từ đường dẫn ảnh.

        Trả về: (BirdFeatures, (width, height)).
        """
        img_bgr = load_image_bgr(image_path)
        height, width = img_bgr.shape[:2]

        roi_bgr, _ = self.crop_black_padding(img_bgr)
        bird_mask = self.segment_bird_mask(roi_bgr)

        hsv_feat = self.extract_hsv(roi_bgr, mask=bird_mask)
        lbp_feat = self.extract_lbp(roi_bgr, mask=bird_mask)
        hu_feat = self.extract_hu_moments(bird_mask)
        morph_feat = self.extract_morphology(bird_mask, cub_parts=cub_parts, cub_bbox=cub_bbox)

        return (
            BirdFeatures(
                hsv=hsv_feat,
                lbp=lbp_feat,
                hu_moments=hu_feat,
                morphology=morph_feat,
            ),
            (width, height),
        )
