"""Bộ kiểm thử tự động cho Hệ CSDL lưu trữ ảnh chim và 4 đặc trưng đúng theo báo cáo.

Kiểm tra toàn diện:
1. Khởi tạo schema (6 bảng, chỉ mục, view).
2. Thêm loài, thêm ảnh đơn & lô cùng 4 đặc trưng (HSV, LBP, Hu Moments, GLCM).
3. Kiểm tra độ chính xác số học khi lưu BLOB/JSON và truy xuất ngược lại.
4. Kiểm tra các ràng buộc toàn vẹn (UNIQUE image_path, FOREIGN KEY, ON DELETE CASCADE, CHECK).
5. Kiểm tra cập nhật và xóa bản ghi.
6. Kiểm tra các phương thức truy xuất (theo ID, tên file, đường dẫn, loài, lọc GLCM, ma trận NumPy).
7. Kiểm tra tính đúng đắn toán học của thuật toán trích xuất GLCM (32 mức xám, d=1..3, 4 hướng).
8. Kiểm tra tích hợp trích xuất đặc trưng từ ảnh thật trong Processed_Birds và CSDL 1000 ảnh.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DB_PATH, DEFAULT_PROCESSED_DIR
from src.db_manager import BirdDatabaseManager
from src.feature_extractor import BirdFeatureExtractor
from src.models import (
    BirdFeatures,
    BirdImageRecord,
    GLCMFeature,
    HSVFeature,
    HuMomentsFeature,
    LBPFeature,
)


def _make_sample_record(
    file_name: str,
    image_path: str,
    species_name: str,
    species_code: str,
    cub_class_id: int,
    seed: int = 42,
    glcm_contrast: float = 12.5,
    glcm_homogeneity: float = 0.55,
) -> BirdImageRecord:
    rng = np.random.default_rng(seed)
    hsv_hist = rng.random(128, dtype=np.float32)
    hsv_hist /= hsv_hist.sum()

    lbp_hist = rng.random(59, dtype=np.float32)
    lbp_hist /= lbp_hist.sum()

    hu_log = rng.uniform(-10.0, 10.0, size=7).astype(np.float32)
    hu_raw = np.power(10.0, -np.abs(hu_log)).astype(np.float64)

    asm_val = 0.04
    features = BirdFeatures(
        hsv=HSVFeature(
            histogram=hsv_hist,
            h_bins=8,
            s_bins=4,
            v_bins=4,
            dominant_hue=33.75,
            mean_h=40.5,
            mean_s=110.2,
            mean_v=145.8,
        ),
        lbp=LBPFeature(
            histogram=lbp_hist,
            neighbors_p=8,
            radius_r=1.0,
            method="uniform",
            texture_entropy=5.1234,
            texture_energy=0.0456,
        ),
        hu_moments=HuMomentsFeature(
            log_moments=hu_log,
            raw_moments=hu_raw,
            contour_area=18450.5,
            aspect_ratio=1.125,
        ),
        glcm=GLCMFeature(
            contrast=glcm_contrast,
            dissimilarity=round(glcm_contrast * 0.2, 6),
            homogeneity=glcm_homogeneity,
            asm=asm_val,
            energy=0.2,
            correlation=0.78,
            levels=32,
            distances=(1, 2, 3),
            angles_deg=(0, 45, 90, 135),
        ),
    )
    return BirdImageRecord(
        file_name=file_name,
        image_path=image_path,
        species_name=species_name,
        species_code=species_code,
        cub_class_id=cub_class_id,
        width=320,
        height=240,
        file_format="jpg",
        file_size_bytes=15200,
        orientation="right",
        source_dataset="CUB-200-2011",
        source_url="https://data.caltech.edu/records/65de6-vp158",
        license_status="Noncommercial research/education; individual image rights retained",
        provenance_verified=True,
        features=features,
    )


class TestBirdDatabase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "test_birds.db"
        self.db = BirdDatabaseManager(self.db_path)
        self.db.initialize_schema()

    def tearDown(self) -> None:
        self.db.close()
        self._tmp_dir.cleanup()

    def test_01_schema_tables_and_views_created(self) -> None:
        cur = self.db._conn.cursor()
        tables = {
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        expected_tables = {
            "species",
            "images",
            "feature_hsv",
            "feature_lbp",
            "feature_hu_moments",
            "feature_glcm",
        }
        self.assertTrue(expected_tables.issubset(tables))
        self.assertNotIn("feature_morphology", tables)

        views = {
            r[0]
            for r in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='view'"
            ).fetchall()
        }
        self.assertIn("v_bird_features_summary", views)

    def test_02_insert_and_retrieve_exact_roundtrip(self) -> None:
        rec = _make_sample_record(
            file_name="bird_test_1.jpg",
            image_path="C:/dataset/bird_test_1.jpg",
            species_name="Black footed Albatross",
            species_code="001.Black_footed_Albatross",
            cub_class_id=1,
            seed=101,
            glcm_contrast=18.25,
            glcm_homogeneity=0.42,
        )
        image_id = self.db.add_bird_image(rec)
        self.assertGreater(image_id, 0)

        fetched = self.db.get_image_by_id(image_id)
        self.assertIsNotNone(fetched)
        assert fetched is not None

        self.assertEqual(fetched.file_name, rec.file_name)
        self.assertEqual(fetched.species_name, rec.species_name)
        self.assertEqual(fetched.image_path, "C:/dataset/bird_test_1.jpg")
        self.assertEqual(fetched.source_dataset, "CUB-200-2011")
        self.assertIn("caltech.edu", fetched.source_url)
        self.assertIn("Noncommercial", fetched.license_status)
        self.assertTrue(fetched.provenance_verified)
        self.assertTrue(np.allclose(fetched.features.hsv.histogram, rec.features.hsv.histogram, atol=1e-6))
        self.assertTrue(np.allclose(fetched.features.lbp.histogram, rec.features.lbp.histogram, atol=1e-6))
        self.assertTrue(np.allclose(fetched.features.hu_moments.log_moments, rec.features.hu_moments.log_moments, atol=1e-6))
        self.assertTrue(np.allclose(fetched.features.glcm.vector, rec.features.glcm.vector, atol=1e-6))
        self.assertEqual(fetched.features.glcm.levels, 32)
        self.assertEqual(fetched.features.glcm.distances, (1, 2, 3))
        self.assertEqual(fetched.features.glcm.angles_deg, (0, 45, 90, 135))

        # Kiểm tra truy xuất theo file_name và theo đường dẫn
        self.assertEqual(self.db.get_image_by_filename("bird_test_1.jpg").image_id, image_id)
        self.assertEqual(self.db.get_image_by_path("C:/dataset/bird_test_1.jpg").image_id, image_id)

    def test_03_unique_constraint_and_overwrite(self) -> None:
        rec1 = _make_sample_record(
            "bird_dup.jpg", "C:/dataset/bird_dup.jpg", "Sooty Albatross", "003.Sooty_Albatross", 3, seed=1, glcm_contrast=9.5
        )
        img_id = self.db.add_bird_image(rec1)

        # Không cho chèn trùng image_path khi overwrite=False
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.add_bird_image(rec1, overwrite=False)

        # Cho phép ghi đè khi overwrite=True
        rec2 = _make_sample_record(
            "bird_dup.jpg", "C:/dataset/bird_dup.jpg", "Sooty Albatross", "003.Sooty_Albatross", 3, seed=2, glcm_contrast=24.75
        )
        img_id2 = self.db.add_bird_image(rec2, overwrite=True)
        self.assertEqual(img_id, img_id2)
        fetched = self.db.get_image_by_id(img_id)
        self.assertAlmostEqual(fetched.features.glcm.contrast, 24.75, places=6)

    def test_04_delete_cascade_and_update_features(self) -> None:
        rec = _make_sample_record(
            "bird_del.jpg", "C:/dataset/bird_del.jpg", "Crested Auklet", "005.Crested_Auklet", 5, seed=5, glcm_contrast=7.25
        )
        img_id = self.db.add_bird_image(rec)

        # Cập nhật đặc trưng
        new_rec = _make_sample_record(
            "bird_del.jpg", "C:/dataset/bird_del.jpg", "Crested Auklet", "005.Crested_Auklet", 5, seed=9, glcm_contrast=15.8
        )
        self.assertTrue(self.db.update_image_features(img_id, new_rec.features))
        self.assertAlmostEqual(self.db.get_image_by_id(img_id).features.glcm.contrast, 15.8, places=6)

        # Xóa ảnh -> kiểm tra ON DELETE CASCADE xóa sạch cả 4 bảng đặc trưng
        self.assertTrue(self.db.delete_image(img_id))
        stats = self.db.get_database_stats()
        for tbl in ("images", "feature_hsv", "feature_lbp", "feature_hu_moments", "feature_glcm"):
            self.assertEqual(stats["table_counts"][tbl], 0)

    def test_05_batch_query_filter_and_feature_matrices(self) -> None:
        records = [
            _make_sample_record("b1.jpg", "C:/d/b1.jpg", "Laysan Albatross", "002.Laysan_Albatross", 2, seed=10, glcm_contrast=6.0, glcm_homogeneity=0.70),
            _make_sample_record("b2.jpg", "C:/d/b2.jpg", "Laysan Albatross", "002.Laysan_Albatross", 2, seed=11, glcm_contrast=9.0, glcm_homogeneity=0.62),
            _make_sample_record("b3.jpg", "C:/d/b3.jpg", "Crested Auklet", "005.Crested_Auklet", 5, seed=12, glcm_contrast=20.0, glcm_homogeneity=0.35),
            _make_sample_record("b4.jpg", "C:/d/b4.jpg", "Least Auklet", "006.Least_Auklet", 6, seed=13, glcm_contrast=25.0, glcm_homogeneity=0.28),
        ]
        ids = self.db.add_bird_images_batch(records)
        self.assertEqual(len(ids), 4)

        # Truy xuất theo tên loài
        albatross = self.db.get_images_by_species("Albatross")
        self.assertEqual(len(albatross), 2)
        auklet = self.db.get_images_by_species("Crested Auklet", exact=True)
        self.assertEqual(len(auklet), 1)

        # Lọc theo GLCM contrast & homogeneity
        low_contrast = self.db.filter_by_glcm_contrast(5.0, 10.0)
        self.assertEqual(len(low_contrast), 2)
        high_homog = self.db.filter_by_glcm_homogeneity(0.60, 1.0)
        self.assertEqual(len(high_homog), 2)

        # Ma trận đặc trưng NumPy
        mats = self.db.get_feature_matrices()
        self.assertEqual(mats["hsv"].shape, (4, 128))
        self.assertEqual(mats["lbp"].shape, (4, 59))
        self.assertEqual(mats["hu_moments"].shape, (4, 7))
        self.assertEqual(mats["glcm"].shape, (4, 6))

    def test_06_glcm_mathematical_properties(self) -> None:
        extractor = BirdFeatureExtractor()

        # Ảnh đồng nhất hoàn toàn: contrast=0, dissimilarity=0, homogeneity=1, asm=1, energy=1, correlation=1
        uniform_img = np.full((64, 64, 3), 120, dtype=np.uint8)
        g_uniform = extractor.extract_glcm(uniform_img)
        self.assertAlmostEqual(g_uniform.contrast, 0.0, places=6)
        self.assertAlmostEqual(g_uniform.dissimilarity, 0.0, places=6)
        self.assertAlmostEqual(g_uniform.homogeneity, 1.0, places=6)
        self.assertAlmostEqual(g_uniform.asm, 1.0, places=6)
        self.assertAlmostEqual(g_uniform.energy, 1.0, places=6)
        self.assertAlmostEqual(g_uniform.correlation, 1.0, places=6)

        # Ảnh nhiễu/kết cấu mạnh: contrast > 0, homogeneity < 1, 0 < asm <= 1, correlation trong [-1, 1]
        rng = np.random.default_rng(7)
        textured_img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        g_tex = extractor.extract_glcm(textured_img)
        self.assertGreater(g_tex.contrast, 0.0)
        self.assertGreater(g_tex.dissimilarity, 0.0)
        self.assertGreater(g_tex.homogeneity, 0.0)
        self.assertLess(g_tex.homogeneity, 1.0)
        self.assertGreater(g_tex.asm, 0.0)
        self.assertLessEqual(g_tex.energy, 1.0)
        self.assertGreaterEqual(g_tex.correlation, -1.0)
        self.assertLessEqual(g_tex.correlation, 1.0)

    def test_07_readonly_and_unverified_provenance_rejection(self) -> None:
        # 1. Bản ghi thiếu nguồn / chưa xác minh từ manifest phải bị verify_database() từ chối
        unverified = _make_sample_record(
            "unv.jpg", "Filtered_Perched_Birds/unv.jpg", "Cardinal", "017.Cardinal", 17, seed=77
        )
        unverified.source_dataset = None
        unverified.source_url = None
        unverified.license_status = None
        unverified.provenance_verified = False
        self.db.add_bird_image(unverified)
        self.db.close()

        # 2. Mở ở chế độ chỉ đọc (mode=ro, query_only=ON): cấm mọi ghi và giữ nguyên SHA-256
        with BirdDatabaseManager(self.db_path, read_only=True) as ro_db:
            report = ro_db.verify_database()
            self.assertTrue(report["opened_read_only"])
            self.assertEqual(report["pragma_query_only"], 1)
            self.assertTrue(report["sha256_unchanged_after_check"])
            self.assertFalse(report["provenance_and_rights"]["provenance_complete_and_verified"])
            self.assertFalse(report["db_checks_passed"])
            self.assertFalse(report["near_duplicate_verified_against_manifest"])
            with self.assertRaises(sqlite3.OperationalError):
                ro_db._conn.execute("DELETE FROM images")

        # Mở lại để tearDown đóng sạch
        self.db = BirdDatabaseManager(self.db_path)

    def test_08_feature_spec_edge_cases_lbp_and_hu(self) -> None:
        extractor = BirdFeatureExtractor()
        rng = np.random.default_rng(123)
        roi = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)

        # A03: LBP khi mask rỗng toàn 0 hoặc sai kích thước phải fallback an toàn và chuẩn hóa L1 = 1
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        wrong_shape_mask = np.ones((32, 32), dtype=np.uint8) * 255
        lbp_full = extractor.extract_lbp(roi, mask=None)
        lbp_empty = extractor.extract_lbp(roi, mask=empty_mask)
        lbp_wrong = extractor.extract_lbp(roi, mask=wrong_shape_mask)
        self.assertTrue(np.allclose(lbp_empty.histogram, lbp_full.histogram, atol=1e-6))
        self.assertTrue(np.allclose(lbp_wrong.histogram, lbp_full.histogram, atol=1e-6))
        self.assertAlmostEqual(float(lbp_empty.histogram.sum()), 1.0, places=5)

        # Ảnh siêu nhỏ < 3x3 trả vector 0 (59 chiều, float32) khớp MinhNVT61/BirdFeatureExtraction
        tiny = np.zeros((2, 2, 3), dtype=np.uint8)
        lbp_tiny = extractor.extract_lbp(tiny)
        self.assertEqual(lbp_tiny.histogram.shape, (59,))
        self.assertEqual(float(lbp_tiny.histogram.sum()), 0.0)

        # A01: Hu Moments trên mặt nạ nhị phân 0/1 với signed log -sign(h)*log10(|h|)
        circle_mask = np.zeros((100, 100), dtype=np.uint8)
        circle_mask[25:75, 20:80] = 255
        hu = extractor.extract_hu_moments(circle_mask)
        self.assertEqual(hu.log_moments.shape, (7,))
        self.assertGreater(float(hu.log_moments[0]), 0.0)  # -sign(>0)*log10(<1) > 0
        self.assertTrue(np.all(np.isfinite(hu.log_moments)))

    def test_09_extract_real_image_and_store(self) -> None:
        try:
            exists = DEFAULT_PROCESSED_DIR.exists()
        except PermissionError:
            self.skipTest(f"Không có quyền đọc thư mục ảnh tại {DEFAULT_PROCESSED_DIR}")
        if not exists:
            self.skipTest(f"Không tìm thấy thư mục ảnh thật tại {DEFAULT_PROCESSED_DIR}")
        jpgs = sorted(DEFAULT_PROCESSED_DIR.glob("*.jpg"))
        if not jpgs:
            self.skipTest(f"Không tìm thấy ảnh *.jpg trong {DEFAULT_PROCESSED_DIR}")
        sample_img = jpgs[0]

        extractor = BirdFeatureExtractor()
        img_id = self.db.add_bird_image_from_path(
            image_path=sample_img,
            species_name="Red winged Blackbird",
            species_code="010.Red_winged_Blackbird",
            cub_class_id=10,
            extractor=extractor,
        )
        fetched = self.db.get_image_by_id(img_id)
        self.assertIsNotNone(fetched)
        assert fetched is not None
        self.assertEqual(fetched.image_path, f"{DEFAULT_PROCESSED_DIR.name}/{sample_img.name}")
        self.assertEqual(fetched.width, 320)
        self.assertEqual(fetched.height, 240)
        self.assertAlmostEqual(float(fetched.features.hsv.histogram.sum()), 1.0, places=4)
        self.assertAlmostEqual(float(fetched.features.lbp.histogram.sum()), 1.0, places=4)
        self.assertEqual(fetched.features.hu_moments.log_moments.shape, (7,))
        self.assertEqual(fetched.features.glcm.vector.shape, (6,))
        self.assertGreaterEqual(fetched.features.glcm.contrast, 0.0)
        self.assertGreater(fetched.features.glcm.homogeneity, 0.0)
        self.assertLessEqual(fetched.features.glcm.homogeneity, 1.0)


class TestPopulatedBirdsDatabase(unittest.TestCase):
    """Kiểm tra trực tiếp file CSDL hoàn chỉnh chứa bộ ảnh Filtered_Perched_Birds_Final_1000 (1000 ảnh, 178 loài)."""

    def test_populated_birds_integrity(self) -> None:
        if not DEFAULT_DB_PATH.exists():
            self.skipTest(f"Chưa chạy scripts/populate_db.py để tạo {DEFAULT_DB_PATH}")

        with BirdDatabaseManager(DEFAULT_DB_PATH, read_only=True) as db:
            stats = db.get_database_stats()
            self.assertTrue(stats["is_integrity_complete"])
            self.assertEqual(stats["table_counts"]["images"], 1000)
            self.assertEqual(stats["table_counts"]["feature_hsv"], 1000)
            self.assertEqual(stats["table_counts"]["feature_lbp"], 1000)
            self.assertEqual(stats["table_counts"]["feature_hu_moments"], 1000)
            self.assertEqual(stats["table_counts"]["feature_glcm"], 1000)
            self.assertEqual(stats["table_counts"]["species"], 178)

            mats = db.get_feature_matrices()
            self.assertEqual(mats["hsv"].shape, (1000, 128))
            self.assertEqual(mats["lbp"].shape, (1000, 59))
            self.assertEqual(mats["hu_moments"].shape, (1000, 7))
            self.assertEqual(mats["glcm"].shape, (1000, 6))

            # Đảm bảo tất cả đường dẫn ảnh đều lưu dạng tương đối portable (Filtered_Perched_Birds/...)
            for p in mats["image_paths"]:
                self.assertTrue(p.startswith("Filtered_Perched_Birds/"))
                self.assertFalse(Path(p).is_absolute())

            self.assertTrue(np.all(np.isfinite(mats["hsv"])))
            self.assertTrue(np.all(np.isfinite(mats["lbp"])))
            self.assertTrue(np.all(np.isfinite(mats["hu_moments"])))
            self.assertTrue(np.all(np.isfinite(mats["glcm"])))

            # Tổng mỗi histogram chuẩn hóa phải xấp xỉ 1.0
            hsv_sums = mats["hsv"].sum(axis=1)
            lbp_sums = mats["lbp"].sum(axis=1)
            self.assertTrue(np.allclose(hsv_sums, 1.0, atol=1e-4))
            self.assertTrue(np.allclose(lbp_sums, 1.0, atol=1e-4))

            # Kiểm tra miền giá trị hợp lý của vector GLCM 6 chiều
            # [contrast, dissimilarity, homogeneity, asm, energy, correlation]
            glcm = mats["glcm"]
            self.assertTrue(np.all(glcm[:, 0] >= 0.0))          # contrast
            self.assertTrue(np.all(glcm[:, 1] >= 0.0))          # dissimilarity
            self.assertTrue(np.all((glcm[:, 2] >= 0.0) & (glcm[:, 2] <= 1.0001)))  # homogeneity
            self.assertTrue(np.all((glcm[:, 3] >= 0.0) & (glcm[:, 3] <= 1.0001)))  # asm
            self.assertTrue(np.all((glcm[:, 4] >= 0.0) & (glcm[:, 4] <= 1.0001)))  # energy
            self.assertTrue(np.all((glcm[:, 5] >= -1.0001) & (glcm[:, 5] <= 1.0001)))  # correlation

            # Kiểm định chỉ đọc toàn diện: SHA-256, PRAGMA integrity_check, foreign_key_check, nguồn & bản quyền
            verify = db.verify_database()
            self.assertTrue(verify["opened_read_only"])
            self.assertEqual(verify["pragma_query_only"], 1)
            self.assertTrue(verify["sha256_unchanged_after_check"])
            self.assertTrue(verify["db_checks_passed"])
            self.assertEqual(verify["pragma_integrity_check"], ["ok"])
            self.assertEqual(verify["pragma_foreign_key_check_errors"], 0)
            self.assertEqual(len(verify["sha256"]), 64)
            self.assertEqual(verify["provenance_and_rights"]["with_source_dataset"], 1000)
            self.assertEqual(verify["provenance_and_rights"]["with_source_url"], 1000)
            self.assertEqual(verify["provenance_and_rights"]["with_license_status"], 1000)
            self.assertEqual(verify["provenance_and_rights"]["with_verified_provenance"], 1000)
            self.assertEqual(verify["duplicate_group_metadata"]["with_duplicate_group_id"], 48)
            self.assertEqual(verify["duplicate_group_metadata"]["without_duplicate_group_id"], 952)
            self.assertEqual(verify["duplicate_group_metadata"]["duplicate_group_id_collisions_in_db"], [])
            # Khi không truyền manifest ngoài, trường near_duplicate_verified_against_manifest phải là False
            self.assertFalse(verify["near_duplicate_verified_against_manifest"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
