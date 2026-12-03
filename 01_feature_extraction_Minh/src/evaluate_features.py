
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
# 3. DANH GIA MOT NHOM DAC TRUNG
# =====================================

def evaluate_feature(names, vectors, distance_function):

    precision_values = []
    recall_values = []

    species_labels = [
        get_species(name) for name in names
    ]

    total = len(names)

    for i in range(total):

        query_species = species_labels[i]

        if not query_species:
            continue

        # Loai chinh anh Query
        candidate_indices = np.array([
            j for j in range(total) if j != i
        ])

        candidate_species = [
            species_labels[j] for j in candidate_indices
        ]

        # Dem anh cung loai trong Gallery
        relevant_total = sum(
            label == query_species
            for label in candidate_species
        )

        if relevant_total == 0:
            continue

        # Lay vector Query
        query_vector = vectors[i]

        # Tinh khoang cach
        distances = distance_function(
            query_vector,
            vectors[candidate_indices]
        )

        # Sap xep va lay Top-K
        sorted_indices = np.argsort(distances)
        k = min(TOP_K, len(sorted_indices))

        top_indices = sorted_indices[:k]

        # Dem so ket qua cung loai
        hits = sum(
            candidate_species[index] == query_species
            for index in top_indices
        )

        precision_values.append(hits / k)
        recall_values.append(hits / relevant_total)

    if not precision_values:
        return 0, 0, 0

    return (
        len(precision_values),
        np.mean(precision_values),
        np.mean(recall_values)
    )


# =====================================
# 4. DANH GIA KET HOP 4 NHOM
# =====================================

def evaluate_combined(gallery):

    names = gallery["names"]

    hsv = gallery["HSV"]
    lbp = gallery["LBP"]
    hu = gallery["HU"]
    glcm = gallery["GLCM"]

    precision_values = []
    recall_values = []

    labels = [
        get_species(name) for name in names
    ]

    for i in range(len(names)):

        query_species = labels[i]

        if not query_species:
            continue

        candidate_indices = np.array([
            j for j in range(len(names)) if j != i
        ])

        candidate_species = [
            labels[j] for j in candidate_indices
        ]

        relevant_total = sum(
            label == query_species
            for label in candidate_species
        )

        if relevant_total == 0:
            continue

        # Tinh khoang cach 4 nhom
        hsv_dist = chi_square_distance(
            hsv[i], hsv[candidate_indices]
        )

        lbp_dist = chi_square_distance(
            lbp[i], lbp[candidate_indices]
        )

        hu_dist = euclidean_distance(
            hu[i], hu[candidate_indices]
        )

        glcm_dist = euclidean_distance(
            glcm[i], glcm[candidate_indices]
        )

        # Chuan hoa va ket hop
        final_distance = (
            normalize_distances(hsv_dist)
            + normalize_distances(lbp_dist)
            + normalize_distances(hu_dist)
            + normalize_distances(glcm_dist)
        ) / 4.0

        sorted_indices = np.argsort(final_distance)
        k = min(TOP_K, len(sorted_indices))

        top_indices = sorted_indices[:k]

        hits = sum(
            candidate_species[index] == query_species
            for index in top_indices
        )

        precision_values.append(hits / k)
        recall_values.append(hits / relevant_total)

    if not precision_values:
        return 0, 0, 0

    return (
        len(precision_values),
        np.mean(precision_values),
        np.mean(recall_values)
    )


# =====================================
# 5. CHUONG TRINH CHINH
# =====================================

def main():

    print("BAT DAU DANH GIA TUNG NHOM DAC TRUNG")

    gallery = load_gallery()

    print("So anh Gallery:", len(gallery["names"]))

    # Cac nhom dac trung va ham khoang cach
    features = [
        ("HSV", gallery["HSV"], chi_square_distance),
        ("LBP", gallery["LBP"], chi_square_distance),
        ("HU", gallery["HU"], euclidean_distance),
        ("GLCM", gallery["GLCM"], euclidean_distance)
    ]

    print("\n========== KET QUA TUNG NHOM ==========")

    print(
        f"{'Nhom':<12}"
        f"{'So Query':<12}"
        f"{'Precision@5':<16}"
        f"{'Recall@5':<12}"
    )

    for name, vectors, distance_function in features:

        count, precision, recall = evaluate_feature(
            gallery["names"],
            vectors,
            distance_function
        )

        print(
            f"{name:<12}"
            f"{count:<12}"
            f"{precision * 100:<16.2f}"
            f"{recall * 100:<12.2f}"
        )

    # Danh gia ket hop
    count, precision, recall = evaluate_combined(gallery)

    print(
        f"{'COMBINED':<12}"
        f"{count:<12}"
        f"{precision * 100:<16.2f}"
        f"{recall * 100:<12.2f}"
    )

    print("\nDANH GIA HOAN TAT.")


if __name__ == "__main__":
    main()
