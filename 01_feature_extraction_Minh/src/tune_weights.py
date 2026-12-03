
import csv
from pathlib import Path

import numpy as np

from .search_query import (
    load_gallery,
    chi_square_distance,
    euclidean_distance,
    normalize_distances
)


# =====================================
# 1. CAU HINH
# =====================================

TOP_K = 5

# Moi bo trong so co dang:
# (HSV, LBP, HU, GLCM)

WEIGHT_CONFIGS = {
    "HSV_100": (1.00, 0.00, 0.00, 0.00),
    "HSV_90":  (0.90, 0.05, 0.03, 0.02),
    "HSV_80":  (0.80, 0.10, 0.05, 0.05),
    "HSV_70":  (0.70, 0.15, 0.10, 0.05),
    "HSV_60":  (0.60, 0.20, 0.10, 0.10),
    "HSV_50":  (0.50, 0.20, 0.15, 0.15),
    "HSV_40":  (0.40, 0.30, 0.15, 0.15),
    "EQUAL":   (0.25, 0.25, 0.25, 0.25)
}


# =====================================
# 2. LAY TEN LOAI CHIM
# =====================================

def get_species(image_name):

    name = Path(image_name).stem
    parts = name.split("_")

    if len(parts) < 3:
        return ""

    return "_".join(parts[2:])


# =====================================
# 3. TAO CAC KHOANG CACH DA CHUAN HOA
# =====================================

def calculate_distances(gallery, query_index, candidate_indices):

    hsv_dist = chi_square_distance(
        gallery["HSV"][query_index],
        gallery["HSV"][candidate_indices]
    )

    lbp_dist = chi_square_distance(
        gallery["LBP"][query_index],
        gallery["LBP"][candidate_indices]
    )

    hu_dist = euclidean_distance(
        gallery["HU"][query_index],
        gallery["HU"][candidate_indices]
    )

    glcm_dist = euclidean_distance(
        gallery["GLCM"][query_index],
        gallery["GLCM"][candidate_indices]
    )

    return (
        normalize_distances(hsv_dist),
        normalize_distances(lbp_dist),
        normalize_distances(hu_dist),
        normalize_distances(glcm_dist)
    )


# =====================================
# 4. DANH GIA CAC BO TRONG SO
# =====================================

def evaluate_weights(gallery):

    names = gallery["names"]

    labels = [
        get_species(name) for name in names
    ]

    # Luu ket qua cua tung bo trong so
    results = {}

    for config_name in WEIGHT_CONFIGS:

        results[config_name] = {
            "precision": [],
            "recall": []
        }

    evaluated_queries = 0
    skipped_queries = 0

    total = len(names)

    for i in range(total):

        query_species = labels[i]

        if not query_species:
            skipped_queries += 1
            continue

        # Loai Query khoi Gallery
        candidate_indices = np.array([
            j for j in range(total) if j != i
        ])

        candidate_labels = [
            labels[j] for j in candidate_indices
        ]

        # Dem anh cung loai trong Gallery
        relevant_total = sum(
            label == query_species
            for label in candidate_labels
        )

        if relevant_total == 0:
            skipped_queries += 1
            continue

        # Tinh khoang cach 4 nhom mot lan
        distances = calculate_distances(
            gallery,
            i,
            candidate_indices
        )

        hsv_dist, lbp_dist, hu_dist, glcm_dist = distances

        # Thu tung bo trong so
        for config_name, weights in WEIGHT_CONFIGS.items():

            w_hsv, w_lbp, w_hu, w_glcm = weights

            final_distance = (
                w_hsv * hsv_dist
                + w_lbp * lbp_dist
                + w_hu * hu_dist
                + w_glcm * glcm_dist
            )

            # Lay Top-K
            sorted_indices = np.argsort(final_distance)

            k = min(TOP_K, len(sorted_indices))

            top_indices = sorted_indices[:k]

            # Dem ket qua cung loai
            hits = sum(
                candidate_labels[index] == query_species
                for index in top_indices
            )

            precision = hits / k
            recall = hits / relevant_total

            results[config_name]["precision"].append(precision)
            results[config_name]["recall"].append(recall)

        evaluated_queries += 1

        if evaluated_queries % 100 == 0:
            print(
                "Da danh gia",
                evaluated_queries,
                "anh Query"
            )

    return results, evaluated_queries, skipped_queries


# =====================================
# 5. LUU KET QUA CSV
# =====================================

def save_results(results):

    output_path = (
        Path(__file__).resolve().parents[1]
        / "output"
        / "weight_results.csv"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "Configuration",
            "HSV",
            "LBP",
            "HU",
            "GLCM",
            "Precision@5",
            "Recall@5"
        ])

        for config_name, weights in WEIGHT_CONFIGS.items():

            precision = np.mean(
                results[config_name]["precision"]
            )

            recall = np.mean(
                results[config_name]["recall"]
            )

            writer.writerow([
                config_name,
                *weights,
                precision * 100,
                recall * 100
            ])

    print("\nDa lu ket qua tai:", output_path)


# =====================================
# 6. CHUONG TRINH CHINH
# =====================================

def main():

    print("BAT DAU THU NGHIEM TRONG SO")

    gallery = load_gallery()

    print("So anh Gallery:", len(gallery["names"]))

    results, evaluated, skipped = evaluate_weights(gallery)

    print("\n========== KET QUA THU NGHIEM ==========")

    print(
        f"{'Cau hinh':<12}"
        f"{'HSV':<8}"
        f"{'LBP':<8}"
        f"{'HU':<8}"
        f"{'GLCM':<8}"
        f"{'Precision@5':<16}"
        f"{'Recall@5':<12}"
    )

    summary = []

    for config_name, weights in WEIGHT_CONFIGS.items():

        precision = np.mean(
            results[config_name]["precision"]
        )

        recall = np.mean(
            results[config_name]["recall"]
        )

        summary.append(
            (config_name, precision, recall)
        )

        print(
            f"{config_name:<12}"
            f"{weights[0]:<8.2f}"
            f"{weights[1]:<8.2f}"
            f"{weights[2]:<8.2f}"
            f"{weights[3]:<8.2f}"
            f"{precision * 100:<16.2f}"
            f"{recall * 100:<12.2f}"
        )

    # Chon cau hinh co Precision cao nhat
    best = max(
        summary,
        key=lambda item: (item[1], item[2])
    )

    print("\n========== CAU HINH TOT NHAT ==========")

    print("Ten:", best[0])
    print(f"Precision@5: {best[1] * 100:.2f}%")
    print(f"Recall@5: {best[2] * 100:.2f}%")

    print("\nSo Query duoc danh gia:", evaluated)
    print("So Query bo qua:", skipped)

    save_results(results)

    print("\nTHU NGHIEM HOAN TAT.")


if __name__ == "__main__":
    main()
