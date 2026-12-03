
from pathlib import Path
import sqlite3
import numpy as np

from .feature_pipeline import extract_image_features


# =====================================
# 1. CAU HINH
# =====================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DB_PATH = Path(
    r"C:\Users\LENOVO\Downloads\bird_database.db"
)

# Thay duong dan nay bang anh Query muon tim kiem
QUERY_IMAGE = ROOT_DIR / "dataset" / "Filtered_Perched_Birds" / "bird_0001_Red_winged_Blackbird.jpg"

TOP_K = 5

# True: bo qua anh Gallery trung ten voi anh Query
# False: van cho phep anh do xuat hien trong ket qua
EXCLUDE_QUERY_FROM_GALLERY = True

EPSILON = 1e-10


# =====================================
# 2. DOC VECTOR TU SQLITE
# =====================================

def read_blob(blob, expected_dim):
    if blob is None:
        raise ValueError("Vector trong SQLite bi rong")

    vector = np.frombuffer(blob, dtype=np.float32).copy()

    if vector.shape != (expected_dim,):
        raise ValueError(
            f"Sai so chieu: mong doi {expected_dim}, "
            f"nhung nhan duoc {len(vector)}"
        )

    if not np.isfinite(vector).all():
        raise ValueError("Vector chua NaN hoac Inf")

    return vector


def load_gallery():
    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Khong tim thay database: {DB_PATH}"
        )

    db_uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)

    try:
        hsv_rows = conn.execute("""
            SELECT images.file_name,
                   feature_hsv.histogram_blob
            FROM images
            JOIN feature_hsv
            ON images.image_id = feature_hsv.image_id
        """).fetchall()

        lbp_rows = conn.execute("""
            SELECT images.file_name,
                   feature_lbp.histogram_blob
            FROM images
            JOIN feature_lbp
            ON images.image_id = feature_lbp.image_id
        """).fetchall()

        hu_rows = conn.execute("""
            SELECT images.file_name,
                   feature_hu_moments.hu1,
                   feature_hu_moments.hu2,
                   feature_hu_moments.hu3,
                   feature_hu_moments.hu4,
                   feature_hu_moments.hu5,
                   feature_hu_moments.hu6,
                   feature_hu_moments.hu7
            FROM images
            JOIN feature_hu_moments
            ON images.image_id = feature_hu_moments.image_id
        """).fetchall()

        glcm_rows = conn.execute("""
            SELECT images.file_name,
                   feature_glcm.vector_blob
            FROM images
            JOIN feature_glcm
            ON images.image_id = feature_glcm.image_id
        """).fetchall()

    finally:
        conn.close()

    # Chuyen du lieu SQLite thanh dictionary
    hsv_map = {
        name: read_blob(blob, 128)
        for name, blob in hsv_rows
    }

    lbp_map = {
        name: read_blob(blob, 59)
        for name, blob in lbp_rows
    }

    hu_map = {
        row[0]: np.asarray(row[1:], dtype=np.float32)
        for row in hu_rows
    }

    glcm_map = {
        name: read_blob(blob, 6)
        for name, blob in glcm_rows
    }

    # Chi giu anh co day du ca 4 nhom dac trung
    common_names = sorted(
        set(hsv_map)
        & set(lbp_map)
        & set(hu_map)
        & set(glcm_map)
    )

    if not common_names:
        raise ValueError(
            "Khong co anh nao co du ca 4 nhom dac trung"
        )

    names = []
    hsv_vectors = []
    lbp_vectors = []
    hu_vectors = []
    glcm_vectors = []

    for name in common_names:
        vectors = [
            hsv_map[name],
            lbp_map[name],
            hu_map[name],
            glcm_map[name]
        ]

        if not all(np.isfinite(v).all() for v in vectors):
            continue

        names.append(name)
        hsv_vectors.append(vectors[0])
        lbp_vectors.append(vectors[1])
        hu_vectors.append(vectors[2])
        glcm_vectors.append(vectors[3])

    if not names:
        raise ValueError("Gallery khong co vector hop le")

    gallery = {
        "names": names,
        "HSV": np.vstack(hsv_vectors),
        "LBP": np.vstack(lbp_vectors),
        "HU": np.vstack(hu_vectors),
        "GLCM": np.vstack(glcm_vectors)
    }

    return gallery


# =====================================
# 3. CAC HAM TINH KHOANG CACH
# =====================================

def chi_square_distance(query, gallery):
    numerator = (gallery - query) ** 2
    denominator = gallery + query + EPSILON

    return 0.5 * np.sum(
        numerator / denominator,
        axis=1
    )


def euclidean_distance(query, gallery):
    return np.linalg.norm(
        gallery - query,
        axis=1
    )


def normalize_distances(distances):
    median_distance = np.median(distances)

    if median_distance <= EPSILON:
        median_distance = 1.0

    return distances / median_distance


# =====================================
# 4. TIM KIEM ANH TUONG DONG
# =====================================

def search(query_path, top_k=TOP_K):

    query_path = Path(query_path)

    if not query_path.is_file():
        raise FileNotFoundError(
            f"Khong tim thay anh Query: {query_path}"
        )

    print("Dang trich xuat dac trung Query...")

    # Query: vector 200 chieu
    query_vector = extract_image_features(query_path)

    if query_vector.shape != (200,):
        raise ValueError(
            f"Query phai co 200 chieu, nhan duoc {query_vector.shape}"
        )

    print("Trich xuat Query thanh cong.")

    # Tach vector Query thanh 4 nhom
    query_hsv = query_vector[0:128]
    query_lbp = query_vector[128:187]
    query_hu = query_vector[187:194]
    query_glcm = query_vector[194:200]

    print("Dang doc Gallery tu SQLite...")

    gallery = load_gallery()

    names = gallery["names"]

    print("So anh Gallery doc duoc:", len(names))

    # Bo qua anh Query neu trung ten voi anh trong Gallery
    if EXCLUDE_QUERY_FROM_GALLERY:
        query_name = query_path.name

        keep_indices = [
            i for i, name in enumerate(names)
            if name != query_name
        ]

        names = [names[i] for i in keep_indices]

        for key in ["HSV", "LBP", "HU", "GLCM"]:
            gallery[key] = gallery[key][keep_indices]

    if len(names) == 0:
        raise ValueError("Gallery khong con anh de so sanh")

    # Tinh khoang cach tung nhom
    hsv_dist = chi_square_distance(
        query_hsv, gallery["HSV"]
    )

    lbp_dist = chi_square_distance(
        query_lbp, gallery["LBP"]
    )

    hu_dist = euclidean_distance(
        query_hu, gallery["HU"]
    )

    glcm_dist = euclidean_distance(
        query_glcm, gallery["GLCM"]
    )

    # Chuan hoa tung nhom de tranh lech thang do
    hsv_norm = normalize_distances(hsv_dist)
    lbp_norm = normalize_distances(lbp_dist)
    hu_norm = normalize_distances(hu_dist)
    glcm_norm = normalize_distances(glcm_dist)

    # Trong so bang nhau cho 4 nhom
    final_distance = (
        hsv_norm
        + lbp_norm
        + hu_norm
        + glcm_norm
    ) / 4.0

    # Sap xep tu gan nhat den xa nhat
    sorted_indices = np.argsort(final_distance)

    top_k = min(top_k, len(names))

    print("\n========== KET QUA QUERY ==========")
    print("Anh Query:", query_path.name)
    print("So anh so sanh:", len(names))
    print("Top:", top_k)

    results = []

    for rank, index in enumerate(sorted_indices[:top_k], 1):

        result = {
            "rank": rank,
            "image_name": names[index],
            "distance": float(final_distance[index]),
            "HSV": float(hsv_dist[index]),
            "LBP": float(lbp_dist[index]),
            "HU": float(hu_dist[index]),
            "GLCM": float(glcm_dist[index])
        }

        results.append(result)

        print(f"\n{rank}. {result['image_name']}")
        print(f"   Distance tong: {result['distance']:.6f}")
        print(f"   HSV:  {result['HSV']:.6f}")
        print(f"   LBP:  {result['LBP']:.6f}")
        print(f"   HU:   {result['HU']:.6f}")
        print(f"   GLCM: {result['GLCM']:.6f}")

    return results


# =====================================
# 5. CHAY CHUONG TRINH
# =====================================

if __name__ == "__main__":
    search(QUERY_IMAGE, TOP_K)
