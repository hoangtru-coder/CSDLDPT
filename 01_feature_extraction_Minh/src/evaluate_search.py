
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
EPSILON = 1e-10


# =====================================
# 2. LAY TEN LOAI CHIM
# =====================================

def get_species(image_name):
    """
    Vi du:
    bird_0001_Red_winged_Blackbird.jpg
    -> Red_winged_Blackbird
    """

    parts = image_name.rsplit(".", 1)[0].split("_")

    if len(parts) < 3:
        return ""

    return "_".join(parts[2:])


# =====================================
# 3. DANH GIA TIM KIEM
# =====================================

def evaluate():

    print("BAT DAU DANH GIA TIM KIEM")

    gallery = load_gallery()

    names = gallery["names"]
    hsv = gallery["HSV"]
    lbp = gallery["LBP"]
    hu = gallery["HU"]
    glcm = gallery["GLCM"]

    total_images = len(names)

    print("So anh Gallery:", total_images)

    species_labels = [
        get_species(name) for name in names
    ]

    precision_values = []
    recall_values = []

    evaluated_queries = 0
    skipped_queries = 0

    for i in range(total_images):

        query_species = species_labels[i]

        # Bo qua anh khong tach duoc ten loai
        if not query_species:
            skipped_queries += 1
            continue

        # Loai chinh anh Query khoi Gallery
        candidate_indices = np.array([
            j for j in range(total_images) if j != i
        ])

        candidate_names = [
            names[j] for j in candidate_indices
        ]

        candidate_species = [
            species_labels[j] for j in candidate_indices
        ]

        # Dem so anh cung loai trong Gallery
        relevant_total = sum(
            label == query_species
            for label in candidate_species
        )

        # Khong danh gia neu khong co anh cung loai de tim
        if relevant_total == 0:
            skipped_queries += 1
            continue

        # Lay vector Query tu Gallery da luu
        query_hsv = hsv[i]
        query_lbp = lbp[i]
        query_hu = hu[i]
        query_glcm = glcm[i]

        # Tinh khoang cach tung nhom
        hsv_dist = chi_square_distance(
            query_hsv, hsv[candidate_indices]
        )

        lbp_dist = chi_square_distance(
            query_lbp, lbp[candidate_indices]
        )

        hu_dist = euclidean_distance(
            query_hu, hu[candidate_indices]
        )

        glcm_dist = euclidean_distance(
            query_glcm, glcm[candidate_indices]
        )

        # Chuan hoa va ket hop 4 nhom
        final_distance = (
            normalize_distances(hsv_dist)
            + normalize_distances(lbp_dist)
            + normalize_distances(hu_dist)
            + normalize_distances(glcm_dist)
        ) / 4.0

        # Lay Top-K
        sorted_indices = np.argsort(final_distance)
        k = min(TOP_K, len(sorted_indices))

        top_indices = sorted_indices[:k]

        # Dem so anh Top-K cung loai voi Query
        hits = sum(
            candidate_species[index] == query_species
            for index in top_indices
        )

        precision = hits / k
        recall = hits / relevant_total

        precision_values.append(precision)
        recall_values.append(recall)

        evaluated_queries += 1

        if evaluated_queries % 100 == 0:
            print(
                "Da danh gia",
                evaluated_queries,
                "anh Query"
            )

    # =====================================
    # 4. TONG HOP KET QUA
    # =====================================

    print("\n========== KET QUA DANH GIA ==========")

    print("Tong so anh Gallery:", total_images)
    print("So Query duoc danh gia:", evaluated_queries)
    print("So Query bo qua:", skipped_queries)

    if evaluated_queries == 0:
        print("Khong co Query hop le de danh gia.")
        return

    mean_precision = np.mean(precision_values)
    mean_recall = np.mean(recall_values)

    print(f"Precision@{TOP_K}: {mean_precision:.4f}")
    print(f"Recall@{TOP_K}: {mean_recall:.4f}")

    print(
        f"Precision@{TOP_K} (%): "
        f"{mean_precision * 100:.2f}%"
    )

    print(
        f"Recall@{TOP_K} (%): "
        f"{mean_recall * 100:.2f}%"
    )

    print("\nDANH GIA HOAN TAT.")


# =====================================
# 5. CHAY CHUONG TRINH
# =====================================

if __name__ == "__main__":
    evaluate()
