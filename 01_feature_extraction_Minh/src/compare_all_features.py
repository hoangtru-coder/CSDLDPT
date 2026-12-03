
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd


# =========================
# 1. CAU HINH DUONG DAN
# =========================

ROOT_DIR = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT_DIR / "output" / "features.csv"

DB_PATH = Path(
    r"C:\Users\LENOVO\Downloads\bird_database.db"
)

REPORT_PATH = ROOT_DIR / "output" / "parity_report.csv"

# Dung sai so sanh
RTOL = 1e-5
ATOL = 1e-6


# =========================
# 2. CAC HAM HO TRO
# =========================

def find_image_column(df):
    """Tim cot ten anh trong CSV."""
    for col in ["image_name", "file_name", "filename"]:
        if col in df.columns:
            return col

    raise ValueError("Khong tim thay cot ten anh trong CSV")


def sort_feature_columns(columns):
    """Sap xep cot theo so thu tu."""
    def get_number(name):
        try:
            return int(name.split("_")[-1])
        except ValueError:
            return 0

    return sorted(columns, key=get_number)


def compare_group(name, csv_df, image_col, db_rows,
                  csv_prefix, expected_dim):
    """Doi chieu mot nhom dac trung."""

    feature_cols = [
        col for col in csv_df.columns
        if col.startswith(csv_prefix)
    ]

    feature_cols = sort_feature_columns(feature_cols)

    print(f"\n========== {name} ==========")

    if len(feature_cols) != expected_dim:
        print("SAI SO CHIEU CSV:", len(feature_cols))
        return {
            "feature": name,
            "csv_images": len(csv_df),
            "db_images": len(db_rows),
            "matched": 0,
            "missing": 0,
            "max_diff": None,
            "result": "FAIL - sai so chieu"
        }

    csv_map = {}

    for _, row in csv_df.iterrows():
        filename = str(row[image_col])
        vector = row[feature_cols].to_numpy(dtype=np.float32)
        csv_map[filename] = vector

    db_map = {}

    for filename, vector in db_rows:
        filename = str(filename)

        if isinstance(vector, (bytes, bytearray, memoryview)):
            vector = np.frombuffer(vector, dtype=np.float32)
        else:
            vector = np.asarray(vector, dtype=np.float32)

        db_map[filename] = vector

    matched = 0
    missing = 0
    errors = 0
    max_diff = 0.0

    for filename, db_vector in db_map.items():

        if filename not in csv_map:
            missing += 1
            continue

        csv_vector = csv_map[filename]

        if len(db_vector) != expected_dim:
            errors += 1
            continue

        if len(csv_vector) != expected_dim:
            errors += 1
            continue

        if not np.all(np.isfinite(db_vector)):
            errors += 1
            continue

        if not np.all(np.isfinite(csv_vector)):
            errors += 1
            continue

        diff = np.max(np.abs(db_vector - csv_vector))
        max_diff = max(max_diff, float(diff))

        matched += 1

    # So sanh lai tung anh
    failed = 0

    for filename, db_vector in db_map.items():
        if filename not in csv_map:
            continue

        csv_vector = csv_map[filename]

        if len(db_vector) != expected_dim:
            continue

        if len(csv_vector) != expected_dim:
            continue

        if not np.all(np.isfinite(db_vector)):
            continue

        if not np.all(np.isfinite(csv_vector)):
            continue

        if not np.allclose(
            db_vector,
            csv_vector,
            rtol=RTOL,
            atol=ATOL
        ):
            failed += 1

    passed = (
        matched == len(db_map)
        and missing == 0
        and errors == 0
        and failed == 0
    )

    result = "PASS" if passed else "FAIL"

    print("So cot CSV:", len(feature_cols))
    print("So anh SQLite:", len(db_map))
    print("So anh CSV:", len(csv_map))
    print("So anh doi chieu:", matched)
    print("So anh thieu:", missing)
    print("So loi vector:", errors)
    print("So anh sai lech:", failed)
    print("Sai lech lon nhat:", max_diff)
    print("Ket qua:", result)

    return {
        "feature": name,
        "csv_images": len(csv_map),
        "db_images": len(db_map),
        "matched": matched,
        "missing": missing,
        "errors": errors,
        "failed": failed,
        "max_diff": max_diff,
        "result": result
    }


# =========================
# 3. DOC CSV
# =========================

def main():

    print("BAT DAU DOI CHIEU CSV - SQLITE")

    if not CSV_PATH.exists():
        print("Khong tim thay CSV:", CSV_PATH)
        return

    if not DB_PATH.exists():
        print("Khong tim thay database:", DB_PATH)
        return

    csv_df = pd.read_csv(CSV_PATH)
    image_col = find_image_column(csv_df)

    print("So anh trong CSV:", len(csv_df))
    print("Cot ten anh:", image_col)

    # Kiem tra ten anh trung
    duplicate_csv = csv_df[image_col].duplicated().sum()
    print("Ten anh trung trong CSV:", duplicate_csv)

    # Mo database chi doc
    db_uri = DB_PATH.resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(db_uri, uri=True)

    try:
        # HSV: 128 chieu
        hsv_rows = conn.execute("""
            SELECT images.file_name,
                   feature_hsv.histogram_blob
            FROM images
            JOIN feature_hsv
            ON images.image_id = feature_hsv.image_id
        """).fetchall()

        # LBP: 59 chieu
        lbp_rows = conn.execute("""
            SELECT images.file_name,
                   feature_lbp.histogram_blob
            FROM images
            JOIN feature_lbp
            ON images.image_id = feature_lbp.image_id
        """).fetchall()

        # Hu: 7 chieu, doc truc tiep 7 cot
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

        # Chuyen Hu thanh vector
        hu_rows = [
            (row[0], np.asarray(row[1:], dtype=np.float32))
            for row in hu_rows
        ]

        # GLCM: 6 chieu
        glcm_rows = conn.execute("""
            SELECT images.file_name,
                   feature_glcm.vector_blob
            FROM images
            JOIN feature_glcm
            ON images.image_id = feature_glcm.image_id
        """).fetchall()

    finally:
        conn.close()

    # =========================
    # 4. DOI CHIEU 4 NHOM
    # =========================

    reports = []

    reports.append(
        compare_group(
            "HSV", csv_df, image_col,
            hsv_rows, "HSV_", 128
        )
    )

    reports.append(
        compare_group(
            "LBP", csv_df, image_col,
            lbp_rows, "LBP_", 59
        )
    )

    reports.append(
        compare_group(
            "HU", csv_df, image_col,
            hu_rows, "HU_", 7
        )
    )

    reports.append(
        compare_group(
            "GLCM", csv_df, image_col,
            glcm_rows, "GLCM_", 6
        )
    )

    # =========================
    # 5. LUU BAO CAO
    # =========================

    report_df = pd.DataFrame(reports)
    report_df.to_csv(REPORT_PATH, index=False)

    print("\n========== TONG KET ==========")
    print(report_df.to_string(index=False))

    if all(item["result"] == "PASS" for item in reports):
        print("\nTAT CA 4 NHOM DAC TRUNG DEU DAT.")
    else:
        print("\nCO NHOM DAC TRUNG CHUA DAT.")

    print("\nDa luu bao cao:", REPORT_PATH)


if __name__ == "__main__":
    main()
