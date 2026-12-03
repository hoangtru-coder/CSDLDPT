import cv2
import numpy as np
import math


def crop_black_padding(img_bgr, threshold=2.5):
    """Cắt dải padding đen do pad_to_square tạo ra; trả ROI và tọa độ crop."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    row_means, col_means = gray.mean(axis=1), gray.mean(axis=0)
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
    if (bottom - top) < 16 or (right - left) < 16:
        return img_bgr, (0, h, 0, w)
    return img_bgr[top:bottom, left:right], (top, bottom, left, right)


def segment_bird_mask(roi_bgr):
    """Tách mask chim theo thuật toán của Người 1 (Lab, border prior, Otsu)."""
    h, w = roi_bgr.shape[:2]
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    bw = max(2, min(h, w) // 20)
    border_pixels = np.concatenate([
        lab[:bw, :, :].reshape(-1, 3), lab[-bw:, :, :].reshape(-1, 3),
        lab[:, :bw, :].reshape(-1, 3), lab[:, -bw:, :].reshape(-1, 3)
    ], axis=0)
    bg_median = np.median(border_pixels, axis=0)
    dist_map = np.linalg.norm(lab - bg_median, axis=2)
    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    norm_r2 = ((yy - cy) / (0.65 * h)) ** 2 + ((xx - cx) / (0.65 * w)) ** 2
    center_prior = np.exp(-0.5 * norm_r2).astype(np.float32)
    saliency = dist_map * (0.55 + 0.45 * center_prior)
    saliency_u8 = cv2.normalize(saliency, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(saliency_u8, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_mask = np.zeros((h, w), dtype=np.uint8)
    if n_labels > 1:
        best_score, best_label = -1.0, 1
        for label in range(1, n_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            cc_x, cc_y = centroids[label]
            center_distance = math.hypot((cc_x-cx)/max(w,1), (cc_y-cy)/max(h,1))
            score = area / (1.0 + 2.5 * center_distance)
            if score > best_score:
                best_score, best_label = score, label
        best_mask[labels == best_label] = 255
    fg_ratio = float(np.count_nonzero(best_mask)) / max(float(h*w), 1.0)
    if fg_ratio < 0.08 or fg_ratio > 0.95:
        best_mask.fill(0)
        cv2.ellipse(best_mask, (w//2, h//2), (int(w*0.40), int(h*0.40)),
                    0, 0, 360, 255, -1)
    return best_mask


def prepare_image_and_mask(image):
    """Dùng chung crop padding và mask cho các nhóm feature."""
    roi, crop_info = crop_black_padding(image)
    return roi, segment_bird_mask(roi), crop_info
