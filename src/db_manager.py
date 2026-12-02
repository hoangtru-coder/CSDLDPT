"""Lớp quản trị Cơ Sở Dữ Liệu SQLite cho hệ thống lưu trữ và tìm kiếm ảnh chim.

Cung cấp đầy đủ các chức năng:
- Khởi tạo cấu trúc CSDL từ file schema.sql (6 bảng, khóa ngoại, chỉ mục, view).
- Thêm mới / cập nhật / xóa ảnh chim cùng toàn bộ 4 đặc trưng đúng theo báo cáo
  (HSV Color Histogram, LBP Texture, Hu Moments, GLCM Texture)
  đảm bảo tính nguyên tử (ACID transaction) và toàn vẹn tham chiếu.
- Truy xuất dữ liệu ảnh và đặc trưng theo nhiều tiêu chí (ID, tên file, đường dẫn,
  tên loài, khoảng đặc trưng màu sắc/kết cấu GLCM, hoặc toàn bộ ma trận đặc trưng NumPy).
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote
import numpy as np

from config import DEFAULT_DB_PATH, SCHEMA_PATH
from .models import (
    BirdFeatures,
    BirdImageRecord,
    GLCMFeature,
    HSVFeature,
    HuMomentsFeature,
    LBPFeature,
)


def _array_to_blob(arr: np.ndarray) -> bytes:
    """Chuyển vector NumPy sang chuỗi byte float32 để lưu vào cột BLOB."""
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


def _blob_to_array(blob: bytes, expected_dim: int) -> np.ndarray:
    """Giải mã cột BLOB về vector NumPy float32."""
    arr = np.frombuffer(blob, dtype=np.float32).copy()
    if arr.size != expected_dim:
        raise ValueError(f"Kích thước BLOB giải mã ({arr.size}) khác vector_dim ({expected_dim}).")
    return arr


def _array_to_json(arr: np.ndarray, decimals: int = 6) -> str:
    """Chuyển vector sang chuỗi JSON gọn gàng để kiểm tra trực quan."""
    return json.dumps([round(float(x), decimals) for x in arr.ravel()])


class BirdDatabaseManager:
    """Quản trị kết nối, ghi và truy xuất CSDL ảnh chim & 4 đặc trưng."""

    def __init__(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        schema_path: str | Path = SCHEMA_PATH,
        read_only: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.schema_path = Path(schema_path)
        self.read_only = bool(read_only)
        if self.read_only:
            if not self.db_path.exists():
                raise FileNotFoundError(f"Không tìm thấy file CSDL để mở chỉ đọc: {self.db_path}")
            uri = f"file:{quote(self.db_path.resolve().as_posix(), safe='/:')}?mode=ro"
            self._conn = sqlite3.connect(uri, uri=True)
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._configure_connection()

    def _configure_connection(self) -> None:
        self._conn.execute("PRAGMA foreign_keys = ON;")
        if self.read_only:
            # Bảo đảm tuyệt đối không ghi, không thay đổi journal_mode trên snapshot
            self._conn.execute("PRAGMA query_only = ON;")
        else:
            self._conn.execute("PRAGMA journal_mode = DELETE;")
            self._conn.execute("PRAGMA synchronous = NORMAL;")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None  # type: ignore[assignment]

    def __enter__(self) -> "BirdDatabaseManager":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # 1. Khởi tạo cấu trúc CSDL
    # ------------------------------------------------------------------
    def initialize_schema(self) -> None:
        """Thực thi file SQL DDL để tạo các bảng, chỉ mục và view."""
        if not self.schema_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file schema SQL: {self.schema_path}")
        sql_script = self.schema_path.read_text(encoding="utf-8")
        self._conn.executescript(sql_script)
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._conn.commit()

    # ------------------------------------------------------------------
    # 2. Chức năng THÊM / CẬP NHẬT / XÓA dữ liệu ảnh và 4 đặc trưng
    # ------------------------------------------------------------------
    def get_or_create_species(
        self,
        species_name: str,
        species_code: Optional[str] = None,
        cub_class_id: Optional[int] = None,
        description: Optional[str] = None,
        commit: bool = True,
    ) -> int:
        """Lấy species_id nếu loài đã tồn tại, ngược lại thêm mới vào bảng species."""
        cur = self._conn.cursor()

        if species_code is not None:
            row = cur.execute(
                "SELECT species_id FROM species WHERE species_code = ?",
                (species_code,),
            ).fetchone()
            if row is not None:
                return int(row["species_id"])

        row = cur.execute(
            "SELECT species_id FROM species WHERE lower(species_name) = lower(?)",
            (species_name.strip(),),
        ).fetchone()
        if row is not None:
            return int(row["species_id"])

        cur.execute(
            """
            INSERT INTO species (cub_class_id, species_code, species_name, description)
            VALUES (?, ?, ?, ?)
            """,
            (cub_class_id, species_code, species_name.strip(), description),
        )
        if commit:
            self._conn.commit()
        return int(cur.lastrowid)

    def _upsert_four_features(self, cur: sqlite3.Cursor, image_id: int, features: BirdFeatures) -> None:
        """Ghi (hoặc ghi đè) đồng bộ cả 4 bảng đặc trưng cho một image_id."""
        hsv = features.hsv
        cur.execute(
            """
            INSERT INTO feature_hsv (
                image_id, h_bins, s_bins, v_bins, vector_dim,
                histogram_blob, histogram_json,
                dominant_hue, mean_h, mean_s, mean_v, is_normalized
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_id) DO UPDATE SET
                h_bins = excluded.h_bins,
                s_bins = excluded.s_bins,
                v_bins = excluded.v_bins,
                vector_dim = excluded.vector_dim,
                histogram_blob = excluded.histogram_blob,
                histogram_json = excluded.histogram_json,
                dominant_hue = excluded.dominant_hue,
                mean_h = excluded.mean_h,
                mean_s = excluded.mean_s,
                mean_v = excluded.mean_v,
                is_normalized = excluded.is_normalized,
                extracted_at = datetime('now', 'localtime')
            """,
            (
                image_id,
                hsv.h_bins,
                hsv.s_bins,
                hsv.v_bins,
                hsv.vector_dim,
                _array_to_blob(hsv.histogram),
                _array_to_json(hsv.histogram),
                float(hsv.dominant_hue),
                float(hsv.mean_h),
                float(hsv.mean_s),
                float(hsv.mean_v),
                1 if hsv.is_normalized else 0,
            ),
        )

        lbp = features.lbp
        cur.execute(
            """
            INSERT INTO feature_lbp (
                image_id, neighbors_p, radius_r, method, vector_dim,
                histogram_blob, histogram_json,
                texture_entropy, texture_energy
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_id) DO UPDATE SET
                neighbors_p = excluded.neighbors_p,
                radius_r = excluded.radius_r,
                method = excluded.method,
                vector_dim = excluded.vector_dim,
                histogram_blob = excluded.histogram_blob,
                histogram_json = excluded.histogram_json,
                texture_entropy = excluded.texture_entropy,
                texture_energy = excluded.texture_energy,
                extracted_at = datetime('now', 'localtime')
            """,
            (
                image_id,
                lbp.neighbors_p,
                float(lbp.radius_r),
                lbp.method,
                lbp.vector_dim,
                _array_to_blob(lbp.histogram),
                _array_to_json(lbp.histogram),
                float(lbp.texture_entropy),
                float(lbp.texture_energy),
            ),
        )

        hu = features.hu_moments
        m = hu.log_moments
        cur.execute(
            """
            INSERT INTO feature_hu_moments (
                image_id, hu1, hu2, hu3, hu4, hu5, hu6, hu7,
                raw_hu_json, vector_blob, contour_area, aspect_ratio
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_id) DO UPDATE SET
                hu1 = excluded.hu1,
                hu2 = excluded.hu2,
                hu3 = excluded.hu3,
                hu4 = excluded.hu4,
                hu5 = excluded.hu5,
                hu6 = excluded.hu6,
                hu7 = excluded.hu7,
                raw_hu_json = excluded.raw_hu_json,
                vector_blob = excluded.vector_blob,
                contour_area = excluded.contour_area,
                aspect_ratio = excluded.aspect_ratio,
                extracted_at = datetime('now', 'localtime')
            """,
            (
                image_id,
                float(m[0]),
                float(m[1]),
                float(m[2]),
                float(m[3]),
                float(m[4]),
                float(m[5]),
                float(m[6]),
                json.dumps([float(x) for x in hu.raw_moments]),
                _array_to_blob(m),
                float(hu.contour_area),
                float(hu.aspect_ratio),
            ),
        )

        glcm = features.glcm
        glcm_vec = glcm.vector
        cur.execute(
            """
            INSERT INTO feature_glcm (
                image_id, levels, distances_json, angles_deg_json, vector_dim,
                contrast, dissimilarity, homogeneity, asm, energy, correlation,
                vector_blob, vector_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(image_id) DO UPDATE SET
                levels = excluded.levels,
                distances_json = excluded.distances_json,
                angles_deg_json = excluded.angles_deg_json,
                vector_dim = excluded.vector_dim,
                contrast = excluded.contrast,
                dissimilarity = excluded.dissimilarity,
                homogeneity = excluded.homogeneity,
                asm = excluded.asm,
                energy = excluded.energy,
                correlation = excluded.correlation,
                vector_blob = excluded.vector_blob,
                vector_json = excluded.vector_json,
                extracted_at = datetime('now', 'localtime')
            """,
            (
                image_id,
                glcm.levels,
                json.dumps(list(glcm.distances)),
                json.dumps(list(glcm.angles_deg)),
                glcm.vector_dim,
                float(glcm.contrast),
                float(glcm.dissimilarity),
                float(glcm.homogeneity),
                float(glcm.asm),
                float(glcm.energy),
                float(glcm.correlation),
                _array_to_blob(glcm_vec),
                _array_to_json(glcm_vec),
            ),
        )

    def _insert_one_record(
        self, cur: sqlite3.Cursor, record: BirdImageRecord, overwrite: bool = False
    ) -> int:
        species_id = self.get_or_create_species(
            species_name=record.species_name,
            species_code=record.species_code,
            cub_class_id=record.cub_class_id,
            commit=False,
        )

        normalized_path = str(Path(record.image_path)).replace("\\", "/")
        existing = cur.execute(
            "SELECT image_id FROM images WHERE image_path = ?",
            (normalized_path,),
        ).fetchone()

        if existing is not None:
            if not overwrite:
                raise sqlite3.IntegrityError(
                    f"Ảnh với đường dẫn '{normalized_path}' đã tồn tại (image_id={existing['image_id']})."
                )
            image_id = int(existing["image_id"])
            cur.execute(
                """
                UPDATE images SET
                    cub_image_id = ?,
                    species_id = ?,
                    file_name = ?,
                    original_rel_path = ?,
                    width = ?,
                    height = ?,
                    file_format = ?,
                    file_size_bytes = ?,
                    orientation = ?,
                    source_dataset = ?,
                    source_url = ?,
                    license_status = ?,
                    provenance_verified = ?,
                    duplicate_group_id = ?
                WHERE image_id = ?
                """,
                (
                    record.cub_image_id,
                    species_id,
                    record.file_name,
                    record.original_rel_path,
                    record.width,
                    record.height,
                    record.file_format,
                    record.file_size_bytes,
                    record.orientation,
                    record.source_dataset,
                    record.source_url,
                    record.license_status,
                    1 if record.provenance_verified else 0,
                    record.duplicate_group_id,
                    image_id,
                ),
            )
        else:
            cur.execute(
                """
                INSERT INTO images (
                    cub_image_id, species_id, file_name, image_path,
                    original_rel_path, width, height, file_format,
                    file_size_bytes, orientation,
                    source_dataset, source_url, license_status,
                    provenance_verified, duplicate_group_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.cub_image_id,
                    species_id,
                    record.file_name,
                    normalized_path,
                    record.original_rel_path,
                    record.width,
                    record.height,
                    record.file_format,
                    record.file_size_bytes,
                    record.orientation,
                    record.source_dataset,
                    record.source_url,
                    record.license_status,
                    1 if record.provenance_verified else 0,
                    record.duplicate_group_id,
                ),
            )
            image_id = int(cur.lastrowid)

        self._upsert_four_features(cur, image_id, record.features)
        return image_id

    def add_bird_image(self, record: BirdImageRecord, overwrite: bool = False) -> int:
        """Thêm 1 ảnh chim cùng toàn bộ 4 đặc trưng trong 1 transaction nguyên tử."""
        cur = self._conn.cursor()
        try:
            image_id = self._insert_one_record(cur, record, overwrite=overwrite)
            self._conn.commit()
            return image_id
        except Exception:
            self._conn.rollback()
            raise

    def add_bird_images_batch(
        self, records: Iterable[BirdImageRecord], overwrite: bool = False
    ) -> List[int]:
        """Thêm hàng loạt ảnh chim và 4 đặc trưng trong cùng một transaction tối ưu tốc độ."""
        cur = self._conn.cursor()
        inserted_ids: List[int] = []
        try:
            for rec in records:
                image_id = self._insert_one_record(cur, rec, overwrite=overwrite)
                inserted_ids.append(image_id)
            self._conn.commit()
            return inserted_ids
        except Exception:
            self._conn.rollback()
            raise

    @staticmethod
    def resolve_image_path(stored_image_path: str, dataset_root: str | Path) -> Path:
        """Ghép đường dẫn tương đối lưu trong CSDL (vd: Processed_Birds/bird_1.jpg)
        với thư mục gốc dữ liệu trên máy người dùng để thu được đường dẫn đầy đủ."""
        p = Path(stored_image_path)
        if p.is_absolute():
            return p
        return Path(dataset_root) / p

    def add_bird_image_from_path(
        self,
        image_path: str | Path,
        species_name: str,
        extractor: Any = None,
        species_code: Optional[str] = None,
        cub_class_id: Optional[int] = None,
        cub_image_id: Optional[int] = None,
        original_rel_path: Optional[str] = None,
        source_dataset: Optional[str] = None,
        source_url: Optional[str] = None,
        license_status: Optional[str] = None,
        provenance_verified: bool = False,
        duplicate_group_id: Optional[str] = None,
        stored_image_path: Optional[str] = None,
        base_dir: Optional[str | Path] = None,
        overwrite: bool = False,
    ) -> int:
        """Hàm tiện ích: tự động trích xuất 4 đặc trưng từ file ảnh rồi lưu vào CSDL.

        Mặc định lưu `image_path` dưới dạng đường dẫn tương đối (vd: `Filtered_Perched_Birds/bird_0001_...jpg`)
        để file CSDL dễ dàng chia sẻ giữa nhiều máy tính khác nhau.
        Không tự gán mặc định nguồn/bản quyền nếu chưa truyền tường minh từ manifest.
        """
        from .feature_extractor import BirdFeatureExtractor

        path = Path(image_path).resolve()
        if extractor is None:
            extractor = BirdFeatureExtractor()

        features, (width, height) = extractor.extract_all(path)
        file_size = path.stat().st_size if path.exists() else None
        file_format = path.suffix.lstrip(".").lower() or "jpg"

        if stored_image_path is not None:
            rel_path_str = stored_image_path.replace("\\", "/")
        elif base_dir is not None:
            rel_path_str = path.relative_to(Path(base_dir).resolve()).as_posix()
        else:
            rel_path_str = f"{path.parent.name}/{path.name}" if path.parent.name else path.name

        record = BirdImageRecord(
            file_name=path.name,
            image_path=rel_path_str,
            species_name=species_name,
            species_code=species_code,
            cub_class_id=cub_class_id,
            cub_image_id=cub_image_id,
            original_rel_path=original_rel_path,
            width=width,
            height=height,
            file_format=file_format,
            file_size_bytes=file_size,
            orientation="right",
            source_dataset=source_dataset,
            source_url=source_url,
            license_status=license_status,
            provenance_verified=provenance_verified,
            duplicate_group_id=duplicate_group_id,
            features=features,
        )
        return self.add_bird_image(record, overwrite=overwrite)

    def update_image_features(self, image_id: int, features: BirdFeatures) -> bool:
        """Cập nhật lại dữ liệu 4 đặc trưng cho một image_id đã có."""
        cur = self._conn.cursor()
        exists = cur.execute(
            "SELECT 1 FROM images WHERE image_id = ?", (image_id,)
        ).fetchone()
        if exists is None:
            return False
        try:
            self._upsert_four_features(cur, image_id, features)
            self._conn.commit()
            return True
        except Exception:
            self._conn.rollback()
            raise

    def delete_image(self, image_id: int) -> bool:
        """Xóa ảnh khỏi bảng images (ON DELETE CASCADE sẽ tự động xóa cả 4 bảng đặc trưng)."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM images WHERE image_id = ?", (image_id,))
        deleted = cur.rowcount > 0
        self._conn.commit()
        return deleted

    # ------------------------------------------------------------------
    # 3. Chức năng TRUY XUẤT dữ liệu ảnh và 4 đặc trưng
    # ------------------------------------------------------------------
    _FULL_SELECT_SQL = """
        SELECT
            i.image_id, i.cub_image_id, i.species_id, i.file_name, i.image_path,
            i.original_rel_path, i.width, i.height, i.file_format,
            i.file_size_bytes, i.orientation,
            i.source_dataset, i.source_url, i.license_status,
            i.provenance_verified, i.duplicate_group_id,
            i.created_at,
            s.cub_class_id, s.species_code, s.species_name,
            hsv.h_bins, hsv.s_bins, hsv.v_bins, hsv.vector_dim AS hsv_dim,
            hsv.histogram_blob AS hsv_blob, hsv.dominant_hue,
            hsv.mean_h, hsv.mean_s, hsv.mean_v, hsv.is_normalized,
            lbp.neighbors_p, lbp.radius_r, lbp.method AS lbp_method,
            lbp.vector_dim AS lbp_dim, lbp.histogram_blob AS lbp_blob,
            lbp.texture_entropy, lbp.texture_energy,
            hu.hu1, hu.hu2, hu.hu3, hu.hu4, hu.hu5, hu.hu6, hu.hu7,
            hu.raw_hu_json, hu.vector_blob AS hu_blob,
            hu.contour_area, hu.aspect_ratio,
            g.levels AS glcm_levels, g.distances_json AS glcm_distances_json,
            g.angles_deg_json AS glcm_angles_deg_json,
            g.contrast AS glcm_contrast, g.dissimilarity AS glcm_dissimilarity,
            g.homogeneity AS glcm_homogeneity, g.asm AS glcm_asm,
            g.energy AS glcm_energy, g.correlation AS glcm_correlation
        FROM images i
        JOIN species s             ON i.species_id = s.species_id
        JOIN feature_hsv hsv       ON i.image_id = hsv.image_id
        JOIN feature_lbp lbp       ON i.image_id = lbp.image_id
        JOIN feature_hu_moments hu ON i.image_id = hu.image_id
        JOIN feature_glcm g        ON i.image_id = g.image_id
    """

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> BirdImageRecord:
        hsv_feat = HSVFeature(
            histogram=_blob_to_array(row["hsv_blob"], int(row["hsv_dim"])),
            h_bins=int(row["h_bins"]),
            s_bins=int(row["s_bins"]),
            v_bins=int(row["v_bins"]),
            dominant_hue=float(row["dominant_hue"]),
            mean_h=float(row["mean_h"]),
            mean_s=float(row["mean_s"]),
            mean_v=float(row["mean_v"]),
            is_normalized=bool(row["is_normalized"]),
        )
        lbp_feat = LBPFeature(
            histogram=_blob_to_array(row["lbp_blob"], int(row["lbp_dim"])),
            neighbors_p=int(row["neighbors_p"]),
            radius_r=float(row["radius_r"]),
            method=str(row["lbp_method"]),
            texture_entropy=float(row["texture_entropy"]),
            texture_energy=float(row["texture_energy"]),
        )
        hu_feat = HuMomentsFeature(
            log_moments=_blob_to_array(row["hu_blob"], 7),
            raw_moments=np.array(json.loads(row["raw_hu_json"]), dtype=np.float64),
            contour_area=float(row["contour_area"]),
            aspect_ratio=float(row["aspect_ratio"]),
        )
        glcm_feat = GLCMFeature(
            contrast=float(row["glcm_contrast"]),
            dissimilarity=float(row["glcm_dissimilarity"]),
            homogeneity=float(row["glcm_homogeneity"]),
            asm=float(row["glcm_asm"]),
            energy=float(row["glcm_energy"]),
            correlation=float(row["glcm_correlation"]),
            levels=int(row["glcm_levels"]),
            distances=tuple(int(d) for d in json.loads(row["glcm_distances_json"])),
            angles_deg=tuple(int(a) for a in json.loads(row["glcm_angles_deg_json"])),
        )
        return BirdImageRecord(
            image_id=int(row["image_id"]),
            cub_image_id=row["cub_image_id"],
            species_id=int(row["species_id"]),
            cub_class_id=row["cub_class_id"],
            species_code=row["species_code"],
            species_name=str(row["species_name"]),
            file_name=str(row["file_name"]),
            image_path=str(row["image_path"]),
            original_rel_path=row["original_rel_path"],
            width=int(row["width"]),
            height=int(row["height"]),
            file_format=str(row["file_format"]),
            file_size_bytes=row["file_size_bytes"],
            orientation=str(row["orientation"]),
            source_dataset=row["source_dataset"],
            source_url=row["source_url"],
            license_status=row["license_status"],
            provenance_verified=bool(row["provenance_verified"]),
            duplicate_group_id=row["duplicate_group_id"],
            created_at=row["created_at"],
            features=BirdFeatures(
                hsv=hsv_feat,
                lbp=lbp_feat,
                hu_moments=hu_feat,
                glcm=glcm_feat,
            ),
        )

    def get_image_by_id(self, image_id: int) -> Optional[BirdImageRecord]:
        """Truy xuất thông tin 1 ảnh cùng đầy đủ 4 đặc trưng theo image_id."""
        row = self._conn.execute(
            f"{self._FULL_SELECT_SQL} WHERE i.image_id = ?",
            (image_id,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_image_by_filename(self, file_name: str) -> Optional[BirdImageRecord]:
        """Truy xuất thông tin ảnh và 4 đặc trưng theo tên file (vd: 'bird_1.jpg')."""
        row = self._conn.execute(
            f"{self._FULL_SELECT_SQL} WHERE i.file_name = ?",
            (file_name,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_image_by_path(self, image_path: str | Path) -> Optional[BirdImageRecord]:
        """Truy xuất thông tin ảnh và 4 đặc trưng theo đường dẫn ảnh."""
        normalized_path = str(Path(image_path)).replace("\\", "/")
        row = self._conn.execute(
            f"{self._FULL_SELECT_SQL} WHERE i.image_path = ?",
            (normalized_path,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def get_images_by_species(
        self, species_query: str, exact: bool = False
    ) -> List[BirdImageRecord]:
        """Truy xuất toàn bộ ảnh và 4 đặc trưng thuộc một loài chim."""
        if exact:
            rows = self._conn.execute(
                f"""
                {self._FULL_SELECT_SQL}
                WHERE lower(s.species_name) = lower(?)
                   OR lower(s.species_code) = lower(?)
                ORDER BY i.image_id ASC
                """,
                (species_query.strip(), species_query.strip()),
            ).fetchall()
        else:
            pattern = f"%{species_query.strip()}%"
            rows = self._conn.execute(
                f"""
                {self._FULL_SELECT_SQL}
                WHERE lower(s.species_name) LIKE lower(?)
                   OR lower(s.species_code) LIKE lower(?)
                ORDER BY i.image_id ASC
                """,
                (pattern, pattern),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_all_images_with_features(
        self, limit: Optional[int] = None, offset: int = 0
    ) -> List[BirdImageRecord]:
        """Truy xuất danh sách tất cả ảnh cùng 4 đặc trưng (có hỗ trợ phân trang)."""
        if limit is not None:
            rows = self._conn.execute(
                f"{self._FULL_SELECT_SQL} ORDER BY i.image_id ASC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        else:
            rows = self._conn.execute(
                f"{self._FULL_SELECT_SQL} ORDER BY i.image_id ASC"
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def filter_by_glcm_contrast(
        self, min_contrast: float, max_contrast: float
    ) -> List[BirdImageRecord]:
        """Truy xuất các ảnh chim có độ tương phản GLCM (contrast) trong [min_contrast, max_contrast]."""
        rows = self._conn.execute(
            f"""
            {self._FULL_SELECT_SQL}
            WHERE g.contrast BETWEEN ? AND ?
            ORDER BY g.contrast ASC
            """,
            (min_contrast, max_contrast),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def filter_by_glcm_homogeneity(
        self, min_homogeneity: float, max_homogeneity: float
    ) -> List[BirdImageRecord]:
        """Truy xuất các ảnh chim có độ đồng nhất GLCM (homogeneity) trong [min_homogeneity, max_homogeneity]."""
        rows = self._conn.execute(
            f"""
            {self._FULL_SELECT_SQL}
            WHERE g.homogeneity BETWEEN ? AND ?
            ORDER BY g.homogeneity ASC
            """,
            (min_homogeneity, max_homogeneity),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def filter_by_dominant_hue(
        self, min_hue: float, max_hue: float
    ) -> List[BirdImageRecord]:
        """Truy xuất các ảnh chim có sắc độ chủ đạo (dominant_hue) nằm trong khoảng cho trước."""
        rows = self._conn.execute(
            f"""
            {self._FULL_SELECT_SQL}
            WHERE hsv.dominant_hue BETWEEN ? AND ?
            ORDER BY hsv.dominant_hue ASC
            """,
            (min_hue, max_hue),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_all_species(self) -> List[Dict[str, Any]]:
        """Lấy danh sách tất cả các loài chim kèm số lượng ảnh và GLCM trung bình."""
        rows = self._conn.execute(
            """
            SELECT
                s.species_id,
                s.cub_class_id,
                s.species_code,
                s.species_name,
                COUNT(i.image_id) AS image_count,
                ROUND(AVG(g.contrast), 4) AS avg_glcm_contrast,
                ROUND(AVG(g.homogeneity), 4) AS avg_glcm_homogeneity
            FROM species s
            LEFT JOIN images i ON s.species_id = i.species_id
            LEFT JOIN feature_glcm g ON i.image_id = g.image_id
            GROUP BY s.species_id
            ORDER BY s.cub_class_id ASC, s.species_name ASC
            """
        ).fetchall()
        return [dict(r) for r in rows]

    def get_feature_matrices(self) -> Dict[str, Any]:
        """Truy xuất toàn bộ 4 đặc trưng dưới dạng ma trận NumPy sẵn sàng cho tìm kiếm CBIR."""
        rows = self._conn.execute(
            """
            SELECT
                i.image_id, i.file_name, i.image_path, s.species_name,
                hsv.vector_dim AS hsv_dim, hsv.histogram_blob AS hsv_blob,
                lbp.vector_dim AS lbp_dim, lbp.histogram_blob AS lbp_blob,
                hu.vector_blob AS hu_blob,
                g.vector_dim AS glcm_dim, g.vector_blob AS glcm_blob
            FROM images i
            JOIN species s             ON i.species_id = s.species_id
            JOIN feature_hsv hsv       ON i.image_id = hsv.image_id
            JOIN feature_lbp lbp       ON i.image_id = lbp.image_id
            JOIN feature_hu_moments hu ON i.image_id = hu.image_id
            JOIN feature_glcm g        ON i.image_id = g.image_id
            ORDER BY i.image_id ASC
            """
        ).fetchall()

        if not rows:
            return {
                "image_ids": np.array([], dtype=np.int64),
                "file_names": [],
                "image_paths": [],
                "species_names": [],
                "hsv": np.empty((0, 0), dtype=np.float32),
                "lbp": np.empty((0, 0), dtype=np.float32),
                "hu_moments": np.empty((0, 7), dtype=np.float32),
                "glcm": np.empty((0, 6), dtype=np.float32),
            }

        image_ids = np.array([int(r["image_id"]) for r in rows], dtype=np.int64)
        file_names = [str(r["file_name"]) for r in rows]
        image_paths = [str(r["image_path"]) for r in rows]
        species_names = [str(r["species_name"]) for r in rows]

        hsv_mat = np.vstack([_blob_to_array(r["hsv_blob"], int(r["hsv_dim"])) for r in rows])
        lbp_mat = np.vstack([_blob_to_array(r["lbp_blob"], int(r["lbp_dim"])) for r in rows])
        hu_mat = np.vstack([_blob_to_array(r["hu_blob"], 7) for r in rows])
        glcm_mat = np.vstack([_blob_to_array(r["glcm_blob"], int(r["glcm_dim"])) for r in rows])

        return {
            "image_ids": image_ids,
            "file_names": file_names,
            "image_paths": image_paths,
            "species_names": species_names,
            "hsv": hsv_mat,
            "lbp": lbp_mat,
            "hu_moments": hu_mat,
            "glcm": glcm_mat,
        }

    def get_database_stats(self) -> Dict[str, Any]:
        """Thống kê tổng quan và kiểm tra tính toàn vẹn dữ liệu trên tất cả 6 bảng."""
        cur = self._conn.cursor()
        counts = {}
        for table in (
            "species",
            "images",
            "feature_hsv",
            "feature_lbp",
            "feature_hu_moments",
            "feature_glcm",
        ):
            counts[table] = int(cur.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        glcm_row = cur.execute(
            """
            SELECT
                MIN(contrast)      AS min_contrast,
                AVG(contrast)      AS avg_contrast,
                MAX(contrast)      AS max_contrast,
                AVG(dissimilarity) AS avg_dissimilarity,
                AVG(homogeneity)   AS avg_homogeneity,
                AVG(asm)           AS avg_asm,
                AVG(energy)        AS avg_energy,
                AVG(correlation)   AS avg_correlation
            FROM feature_glcm
            """
        ).fetchone()

        is_complete = (
            counts["images"]
            == counts["feature_hsv"]
            == counts["feature_lbp"]
            == counts["feature_hu_moments"]
            == counts["feature_glcm"]
        )

        db_size_kb = round(self.db_path.stat().st_size / 1024.0, 2) if self.db_path.exists() else 0.0

        def _r(val: Any) -> Optional[float]:
            return None if val is None else round(float(val), 4)

        return {
            "db_path": str(self.db_path),
            "db_size_kb": db_size_kb,
            "table_counts": counts,
            "is_integrity_complete": is_complete,
            "glcm_stats": {
                "contrast_min": _r(glcm_row["min_contrast"]),
                "contrast_avg": _r(glcm_row["avg_contrast"]),
                "contrast_max": _r(glcm_row["max_contrast"]),
                "dissimilarity_avg": _r(glcm_row["avg_dissimilarity"]),
                "homogeneity_avg": _r(glcm_row["avg_homogeneity"]),
                "asm_avg": _r(glcm_row["avg_asm"]),
                "energy_avg": _r(glcm_row["avg_energy"]),
                "correlation_avg": _r(glcm_row["avg_correlation"]),
            },
        }

    @staticmethod
    def _compute_file_sha256(path: Path) -> str:
        if not path.exists():
            return ""
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def verify_database(
        self,
        gallery_manifest: Optional[str | Path] = None,
        excluded_duplicates: Optional[str | Path] = None,
        features_csv: Optional[str | Path] = None,
        atol: float = 1e-6,
    ) -> Dict[str, Any]:
        """Kiểm định toàn diện snapshot SQLite ở chế độ chỉ đọc phục vụ nghiệm thu nhóm.

        Phạm vi kiểm định tầng CSDL (`db_checks_passed`):
        - Mở kết nối chỉ đọc (mode=ro, PRAGMA query_only=ON) và bảo toàn SHA-256 trước/sau kiểm tra
        - PRAGMA integrity_check và PRAGMA foreign_key_check
        - Số lượng bản ghi đồng bộ trên cả 6 bảng (species, images, 4 bảng đặc trưng)
        - Đường dẫn tương đối portable (không chứa đường dẫn tuyệt đối)
        - Độ đầy đủ nguồn/URL/bản quyền ĐÃ XÁC MINH từ manifest (`provenance_verified = 1`,
          không tự điền mặc định) và không trùng `duplicate_group_id` nội bộ trong bảng `images`
        - Độ đầy đủ, kích thước, chuẩn hóa và không NaN/Inf của cả 4 ma trận đặc trưng

        Phạm vi kiểm định đối chiếu manifest (`manifest_cross_check`):
        - Chỉ được kết luận khi truyền tường minh `gallery_manifest` (và tùy chọn `excluded_duplicates`).
        - Không dùng `db_checks_passed` để thay thế cho kiểm định near-duplicate ở tầng dataset.
        """
        sha256_before = self._compute_file_sha256(self.db_path)

        cur = self._conn.cursor()
        query_only_flag = int(cur.execute("PRAGMA query_only;").fetchone()[0])
        integrity_rows = [str(r[0]) for r in cur.execute("PRAGMA integrity_check;").fetchall()]
        fk_violations = [dict(r) for r in cur.execute("PRAGMA foreign_key_check;").fetchall()]

        stats = self.get_database_stats()
        counts = stats["table_counts"]

        # Kiểm tra mapping ảnh - ID - nhãn - nguồn - quyền sử dụng - duplicate_group_id
        prov = cur.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN cub_image_id IS NOT NULL THEN 1 ELSE 0 END) AS with_cub_id,
                SUM(CASE WHEN original_rel_path IS NOT NULL AND trim(original_rel_path) <> '' THEN 1 ELSE 0 END) AS with_orig_rel_path,
                SUM(CASE WHEN source_dataset IS NOT NULL AND trim(source_dataset) <> '' THEN 1 ELSE 0 END) AS with_source_dataset,
                SUM(CASE WHEN source_url IS NOT NULL AND trim(source_url) <> '' THEN 1 ELSE 0 END) AS with_source_url,
                SUM(CASE WHEN license_status IS NOT NULL AND trim(license_status) <> '' THEN 1 ELSE 0 END) AS with_license_status,
                SUM(CASE WHEN provenance_verified = 1 THEN 1 ELSE 0 END) AS with_verified_provenance,
                SUM(CASE WHEN duplicate_group_id IS NOT NULL AND trim(duplicate_group_id) <> '' THEN 1 ELSE 0 END) AS with_duplicate_group_id,
                SUM(CASE WHEN duplicate_group_id IS NULL OR trim(duplicate_group_id) = '' THEN 1 ELSE 0 END) AS without_duplicate_group_id
            FROM images
            """
        ).fetchone()

        # Kiểm tra xem có >= 2 ảnh nào cùng mang chung 1 duplicate_group_id trong bảng images không
        dup_collisions = [
            {"duplicate_group_id": str(r["duplicate_group_id"]), "count": int(r["cnt"])}
            for r in cur.execute(
                """
                SELECT duplicate_group_id, COUNT(*) AS cnt
                FROM images
                WHERE duplicate_group_id IS NOT NULL AND trim(duplicate_group_id) <> ''
                GROUP BY duplicate_group_id
                HAVING COUNT(*) > 1
                """
            ).fetchall()
        ]

        mats = self.get_feature_matrices()
        n_imgs = len(mats["image_ids"])
        abs_paths = sum(1 for p in mats["image_paths"] if Path(p).is_absolute())
        rel_paths = n_imgs - abs_paths

        hsv_ok = bool(
            n_imgs > 0
            and mats["hsv"].shape == (n_imgs, 128)
            and np.all(np.isfinite(mats["hsv"]))
            and np.allclose(mats["hsv"].sum(axis=1), 1.0, atol=1e-4)
        )
        lbp_ok = bool(
            n_imgs > 0
            and mats["lbp"].shape == (n_imgs, 59)
            and np.all(np.isfinite(mats["lbp"]))
            and np.allclose(mats["lbp"].sum(axis=1), 1.0, atol=1e-4)
        )
        hu_ok = bool(
            n_imgs > 0
            and mats["hu_moments"].shape == (n_imgs, 7)
            and np.all(np.isfinite(mats["hu_moments"]))
        )
        glcm = mats["glcm"]
        glcm_ok = bool(
            n_imgs > 0
            and glcm.shape == (n_imgs, 6)
            and np.all(np.isfinite(glcm))
            and np.all(glcm[:, 0] >= 0.0)
            and np.all(glcm[:, 1] >= 0.0)
            and np.all((glcm[:, 2] >= 0.0) & (glcm[:, 2] <= 1.0001))
            and np.all((glcm[:, 3] >= 0.0) & (glcm[:, 3] <= 1.0001))
            and np.all((glcm[:, 4] >= 0.0) & (glcm[:, 4] <= 1.0001))
            and np.all((glcm[:, 5] >= -1.0001) & (glcm[:, 5] <= 1.0001))
        )

        # Đối chiếu tùy chọn với gallery_manifest.csv và excluded_duplicates.csv
        manifest_report: Dict[str, Any] = {
            "gallery_manifest_checked": False,
            "excluded_duplicates_checked": False,
            "passed": None,
        }
        if gallery_manifest is not None:
            gm_path = Path(gallery_manifest)
            if not gm_path.exists():
                raise FileNotFoundError(f"Không tìm thấy gallery_manifest.csv: {gm_path}")
            gm_rows = {}
            with gm_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    fn = (row.get("file_name") or row.get("filename") or "").strip()
                    if fn:
                        gm_rows[fn] = row

            db_img_rows = cur.execute(
                """
                SELECT file_name, cub_image_id, original_rel_path,
                       source_dataset, source_url, license_status, duplicate_group_id
                FROM images
                """
            ).fetchall()

            missing_in_manifest = 0
            mismatched_provenance = 0
            mismatched_dup_group = 0
            for r in db_img_rows:
                fn = str(r["file_name"])
                m = gm_rows.get(fn)
                if m is None:
                    missing_in_manifest += 1
                    continue
                if (
                    (r["source_dataset"] or "") != m.get("source_dataset", "").strip()
                    or (r["source_url"] or "") != m.get("source_url", "").strip()
                    or (r["license_status"] or "") != m.get("license", "").strip()
                ):
                    mismatched_provenance += 1
                if (r["duplicate_group_id"] or "") != m.get("duplicate_group_id", "").strip():
                    mismatched_dup_group += 1

            manifest_report["gallery_manifest_checked"] = True
            manifest_report["gallery_manifest_path"] = str(gm_path)
            manifest_report["gallery_manifest_rows"] = len(gm_rows)
            manifest_report["missing_in_manifest"] = missing_in_manifest
            manifest_report["mismatched_provenance"] = mismatched_provenance
            manifest_report["mismatched_duplicate_group_id"] = mismatched_dup_group
            manifest_report["passed"] = (
                len(gm_rows) == counts["images"]
                and missing_in_manifest == 0
                and mismatched_provenance == 0
                and mismatched_dup_group == 0
                and len(dup_collisions) == 0
            )

        if excluded_duplicates is not None:
            ed_path = Path(excluded_duplicates)
            if not ed_path.exists():
                raise FileNotFoundError(f"Không tìm thấy excluded_duplicates.csv: {ed_path}")
            excluded_keys = set()
            with ed_path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    key = (row.get("candidate_key") or "").strip()
                    if key:
                        excluded_keys.add(key)
            db_orig_rels = {
                str(r[0])
                for r in cur.execute(
                    "SELECT original_rel_path FROM images WHERE original_rel_path IS NOT NULL"
                ).fetchall()
            }
            leaked_excluded = sorted(db_orig_rels & excluded_keys)
            manifest_report["excluded_duplicates_checked"] = True
            manifest_report["excluded_duplicates_path"] = str(ed_path)
            manifest_report["excluded_duplicates_rows"] = len(excluded_keys)
            manifest_report["leaked_excluded_count"] = len(leaked_excluded)
            if manifest_report["passed"] is None:
                manifest_report["passed"] = len(leaked_excluded) == 0
            else:
                manifest_report["passed"] = bool(manifest_report["passed"]) and (len(leaked_excluded) == 0)

        sha256_after = self._compute_file_sha256(self.db_path)
        sha256_unchanged = bool(sha256_before) and (sha256_before == sha256_after)

        # Đối chiếu tùy chọn 1.000 ảnh × 200 chiều giữa SQLite và features.csv của Người 2 (A06, A08)
        csv_parity_report: Dict[str, Any] = {
            "checked": False,
            "passed": None,
        }
        if features_csv is not None:
            csv_path = Path(features_csv)
            if not csv_path.exists():
                raise FileNotFoundError(f"Không tìm thấy features.csv: {csv_path}")

            expected_cols = (
                ["image_name"]
                + [f"HSV_{i}" for i in range(1, 129)]
                + [f"LBP_{i}" for i in range(1, 60)]
                + [f"HU_{i}" for i in range(1, 8)]
                + [
                    "GLCM_Contrast",
                    "GLCM_Dissimilarity",
                    "GLCM_Homogeneity",
                    "GLCM_ASM",
                    "GLCM_Energy",
                    "GLCM_Correlation",
                ]
            )
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, [])
                csv_rows = list(reader)

            header_exact_order = header == expected_cols
            csv_map: Dict[str, np.ndarray] = {}
            csv_non_finite = 0
            for row in csv_rows:
                if len(row) != 201:
                    continue
                vec = np.array([float(x) for x in row[1:]], dtype=np.float32)
                if not np.all(np.isfinite(vec)):
                    csv_non_finite += 1
                csv_map[row[0].strip()] = vec

            db_fns = mats["file_names"]
            missing_in_csv = [fn for fn in db_fns if fn not in csv_map]
            extra_in_csv = [fn for fn in csv_map if fn not in set(db_fns)]

            if not missing_in_csv and n_imgs > 0:
                csv_mat = np.vstack([csv_map[fn] for fn in db_fns])
                max_diff_hsv = float(np.max(np.abs(mats["hsv"] - csv_mat[:, 0:128])))
                max_diff_lbp = float(np.max(np.abs(mats["lbp"] - csv_mat[:, 128:187])))
                max_diff_hu = float(np.max(np.abs(mats["hu_moments"] - csv_mat[:, 187:194])))
                max_diff_glcm = float(np.max(np.abs(mats["glcm"] - csv_mat[:, 194:200])))
                db_concat = np.hstack([mats["hsv"], mats["lbp"], mats["hu_moments"], mats["glcm"]])
                exact_200d_matches = int(np.sum(np.all(db_concat == csv_mat, axis=1)))
                parity_ok = bool(
                    header_exact_order
                    and len(csv_rows) == n_imgs
                    and len(extra_in_csv) == 0
                    and csv_non_finite == 0
                    and max_diff_hsv <= atol
                    and max_diff_lbp <= atol
                    and max_diff_hu <= atol
                    and max_diff_glcm <= atol
                )
            else:
                max_diff_hsv = max_diff_lbp = max_diff_hu = max_diff_glcm = None
                exact_200d_matches = 0
                parity_ok = False

            csv_parity_report = {
                "checked": True,
                "features_csv_path": str(csv_path),
                "csv_rows": len(csv_rows),
                "csv_columns": len(header),
                "header_exact_200d_order": header_exact_order,
                "csv_non_finite_rows": csv_non_finite,
                "missing_in_csv": len(missing_in_csv),
                "extra_in_csv": len(extra_in_csv),
                "max_abs_diff": {
                    "hsv": max_diff_hsv,
                    "lbp": max_diff_lbp,
                    "hu_moments": max_diff_hu,
                    "glcm": max_diff_glcm,
                },
                "exact_bit_for_bit_200d_matches": exact_200d_matches,
                "passed": parity_ok,
            }

        total_imgs = int(prov["total"] or 0)
        provenance_ok = bool(
            total_imgs > 0
            and int(prov["with_source_dataset"] or 0) == total_imgs
            and int(prov["with_source_url"] or 0) == total_imgs
            and int(prov["with_license_status"] or 0) == total_imgs
            and int(prov["with_verified_provenance"] or 0) == total_imgs
        )

        db_checks_passed = bool(
            integrity_rows == ["ok"]
            and len(fk_violations) == 0
            and stats["is_integrity_complete"]
            and abs_paths == 0
            and provenance_ok
            and len(dup_collisions) == 0
            and hsv_ok
            and lbp_ok
            and hu_ok
            and glcm_ok
            and sha256_unchanged
        )

        return {
            "db_path": str(self.db_path),
            "db_size_bytes": self.db_path.stat().st_size if self.db_path.exists() else 0,
            "db_size_kb": stats["db_size_kb"],
            "opened_read_only": self.read_only,
            "pragma_query_only": query_only_flag,
            "sha256": sha256_after,
            "sha256_unchanged_after_check": sha256_unchanged,
            "pragma_integrity_check": integrity_rows,
            "pragma_foreign_key_check_errors": len(fk_violations),
            "foreign_key_violations": fk_violations,
            "table_counts": counts,
            "is_table_counts_complete": stats["is_integrity_complete"],
            "paths": {
                "total": n_imgs,
                "relative_paths": rel_paths,
                "absolute_paths": abs_paths,
                "sample_path": mats["image_paths"][0] if n_imgs > 0 else None,
            },
            "provenance_and_rights": {
                "total": total_imgs,
                "with_cub_id": int(prov["with_cub_id"] or 0),
                "with_orig_rel_path": int(prov["with_orig_rel_path"] or 0),
                "with_source_dataset": int(prov["with_source_dataset"] or 0),
                "with_source_url": int(prov["with_source_url"] or 0),
                "with_license_status": int(prov["with_license_status"] or 0),
                "with_verified_provenance": int(prov["with_verified_provenance"] or 0),
                "provenance_complete_and_verified": provenance_ok,
            },
            "duplicate_group_metadata": {
                "with_duplicate_group_id": int(prov["with_duplicate_group_id"] or 0),
                "without_duplicate_group_id": int(prov["without_duplicate_group_id"] or 0),
                "duplicate_group_id_collisions_in_db": dup_collisions,
                "note": (
                    "Giá trị NULL ở duplicate_group_id chỉ cho biết bản ghi không được gắn mã nhóm trong DB, "
                    "không tự chứng minh đã kiểm soát near-duplicate ở tầng dataset nếu chưa đối chiếu manifest."
                ),
            },
            "manifest_cross_check": manifest_report,
            "csv_parity_check": csv_parity_report,
            "vectors": {
                "hsv": {"shape": list(mats["hsv"].shape), "valid": hsv_ok},
                "lbp": {"shape": list(mats["lbp"].shape), "valid": lbp_ok},
                "hu_moments": {"shape": list(mats["hu_moments"].shape), "valid": hu_ok},
                "glcm": {"shape": list(mats["glcm"].shape), "valid": glcm_ok},
            },
            "db_checks_passed": db_checks_passed,
            "near_duplicate_verified_against_manifest": bool(
                manifest_report["gallery_manifest_checked"]
                and manifest_report["excluded_duplicates_checked"]
                and manifest_report["passed"]
            ),
        }
