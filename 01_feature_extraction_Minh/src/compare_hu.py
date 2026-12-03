
import cv2
import numpy as np
import math
from pathlib import Path

from mask_utils import crop_black_padding, segment_bird_mask
from hu_feature import extract_hu_feature


def segment_bird_mask_person1(roi_bgr):
    """Tạo mask theo đúng thuật toán của Người 1."""
    h, w = roi_bgr.shape[:2]

    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    bw = max(2, min(h, w) // 20)

    border_pixels = np.concatenate([
        lab[:bw, :, :].reshape(-1, 3),
        lab[-bw:, :, :].reshape(-1, 3),
        lab[:, :bw, :].reshape(-1, 3),
        lab[:, -bw:, :].reshape(-1, 3)
    ], axis=0)

    bg_median = np.median(border_pixels, axis=0)
    dist_map = np.linalg.norm(lab - bg_median, axis=2)

    yy, xx = np.ogrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0

    norm_r2 = ((yy - cy) / (0.65 * h)) ** 2 + \
              ((xx - cx) / (0.65 * w)) ** 2

    center_prior = np.exp(-0.5 * norm_r2).astype(np.float32)

    saliency = dist_map * (0.55 + 0.45 * center_prior)

    saliency_u8 = cv2.normalize(
        saliency, None, 0, 255, cv2.NORM_MINMAX
    ).astype(np.uint8)

    blurred = cv2.GaussianBlur(saliency_u8, (5, 5), 0)

    _, mask = cv2.threshold(
        blurred, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, kernel, iterations=2
    )

    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, kernel, iterations=1
    )

    n_labels, labels, stats, centroids = \
        cv2.connectedComponentsWithStats(mask, connectivity=8)

    best_mask = np.zeros((h, w), dtype=np.uint8)

    if n_labels > 1:
        best_score = -1.0
        best_label = 1

        for label in range(1, n_labels):
            area = float(stats[label, cv2.CC_STAT_AREA])
            cc_x, cc_y = centroids[label]

            distance = math.hypot(
                (cc_x - cx) / max(w, 1),
                (cc_y - cy) / max(h, 1)
            )

            score = area / (1.0 + 2.5 * distance)

            if score > best_score:
                best_score = score
                best_label = label

        best_mask[labels == best_label] = 255

    fg_ratio = np.count_nonzero(best_mask) / float(h * w)

    if fg_ratio < 0.08 or fg_ratio > 0.95:
        best_mask.fill(0)

        cv2.ellipse(
            best_mask,
            (w // 2, h // 2),
            (int(w * 0.40), int(h * 0.40)),
            0, 0, 360, 255, -1
        )

    return best_mask


def hu_person1(mask):
    """Tính Hu theo công thức của Người 1."""
    binary = (mask > 0).astype(np.uint8)

    moments = cv2.moments(binary, binaryImage=True)

    raw_hu = cv2.HuMoments(moments).flatten().astype(np.float64)

    log_hu = np.zeros(7, dtype=np.float64)

    for i, val in enumerate(raw_hu):
        abs_v = abs(float(val))

        if abs_v > 1e-30:
            log_hu[i] = (
                -math.copysign(1.0, val) * math.log10(abs_v)
            )
        else:
            log_hu[i] = 0.0

    return log_hu.astype(np.float32)



if __name__ == "__main__":

    import csv

    dataset_dir = Path("dataset/Filtered_Perched_Birds")
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)

    images = sorted(dataset_dir.glob("*.jpg"))

    if not images:
        print("Khong tim thay anh!")
        exit()

    total = 0
    mask_match = 0
    hu_match = 0
    errors = 0
    max_error = 0.0

    result_path = output_dir / "hu_comparison.csv"

    with open(result_path, "w", newline="", encoding="utf-8-sig") as f:

        writer = csv.writer(f)

        writer.writerow([
            "filename",
            "mask_diff_pixels",
            "max_hu_difference",
            "hu_match"
        ])

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                errors += 1
                continue

            roi, _ = crop_black_padding(image)

            mask_ours = segment_bird_mask(roi)
            mask_person1 = segment_bird_mask_person1(roi)

            mask_diff = np.count_nonzero(
                mask_ours != mask_person1
            )

            hu_ours = extract_hu_feature(roi, mask_ours)
            hu_theirs = hu_person1(mask_person1)

            differences = np.abs(hu_ours - hu_theirs)
            current_max = float(np.max(differences))

            same_hu = np.allclose(
                hu_ours,
                hu_theirs,
                rtol=1e-5,
                atol=1e-6
            )

            total += 1

            if mask_diff == 0:
                mask_match += 1

            if same_hu:
                hu_match += 1

            max_error = max(max_error, current_max)

            writer.writerow([
                image_path.name,
                mask_diff,
                current_max,
                same_hu
            ])

            if total % 100 == 0:
                print(f"Da kiem tra {total}/{len(images)} anh")

    print("\n========== KET QUA DOI CHIEU ==========")
    print("So anh da kiem tra:", total)
    print("Mask khop:", mask_match)
    print("Hu khop:", hu_match)
    print("Anh loi:", errors)
    print("Sai lech Hu lon nhat:", max_error)
    print("File ket qua:", result_path)

    if total == len(images) and mask_match == total and hu_match == total:
        print("\nKET LUAN: TOAN BO MASK VA HU KHOP!")
    else:
        print("\nKET LUAN: CAN KIEM TRA CAC ANH CO SAI LECH!")
