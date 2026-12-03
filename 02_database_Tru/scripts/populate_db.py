"""Script nạp toàn bộ bộ ảnh chim đậu Filtered_Perched_Birds & trích xuất 4 đặc trưng vào CSDL."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_CUB_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_GALLERY_MANIFEST,
    DEFAULT_METADATA_CSV,
    DEFAULT_PROCESSED_DIR,
    GLCM_ANGLES_DEG,
    GLCM_DISTANCES,
    GLCM_LEVELS,
    HSV_BINS,
    LBP_NEIGHBORS_P,
    LBP_RADIUS_R,
)
from src.cub_metadata import load_processed_birds_metadata
from src.db_manager import BirdDatabaseManager
from src.feature_extractor import BirdFeatureExtractor
from src.models import BirdImageRecord


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trích xuất 4 đặc trưng (HSV, LBP, Hu Moments, GLCM) và nạp toàn bộ ảnh chim vào CSDL."
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA_CSV)
    parser.add_argument("--gallery-manifest", type=Path, default=DEFAULT_GALLERY_MANIFEST)
    parser.add_argument("--cub-dir", type=Path, default=DEFAULT_CUB_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Giới hạn số ảnh nạp vào CSDL (0 = nạp toàn bộ thư mục ảnh).",
    )
    parser.add_argument("--reset", action="store_true", help="Tạo mới hoàn toàn file CSDL.")
    args = parser.parse_args()

    if args.reset and args.db.exists():
        args.db.unlink()

    t0 = time.perf_counter()
    print(f"[1/4] Đang đọc metadata từ: {args.metadata_csv}")
    metadata_list = load_processed_birds_metadata(
        processed_dir=args.processed_dir,
        cub_dir=args.cub_dir,
        metadata_csv=args.metadata_csv,
        gallery_manifest=args.gallery_manifest,
        max_images=args.limit if args.limit > 0 else None,
    )
    print(f"      Đã ánh xạ thành công {len(metadata_list)} ảnh trong {args.processed_dir}")

    print("[2/4] Đang trích xuất 4 đặc trưng (HSV, LBP, Hu Moments, GLCM)...")
    extractor = BirdFeatureExtractor(
        hsv_bins=HSV_BINS,
        lbp_neighbors_p=LBP_NEIGHBORS_P,
        lbp_radius_r=LBP_RADIUS_R,
        glcm_levels=GLCM_LEVELS,
        glcm_distances=GLCM_DISTANCES,
        glcm_angles_deg=GLCM_ANGLES_DEG,
    )

    records = []
    t_extract_start = time.perf_counter()
    for idx, meta in enumerate(metadata_list, start=1):
        features, (width, height) = extractor.extract_all(image_path=meta.disk_path)
        records.append(
            BirdImageRecord(
                file_name=meta.file_name,
                image_path=meta.image_path,  # Đường dẫn tương đối: Filtered_Perched_Birds/...
                species_name=meta.species_name,
                species_code=meta.species_code,
                cub_class_id=meta.cub_class_id,
                cub_image_id=meta.cub_image_id,
                original_rel_path=meta.original_rel_path,
                width=width,
                height=height,
                file_format=meta.disk_path.suffix.lstrip(".").lower() or "jpg",
                file_size_bytes=meta.disk_path.stat().st_size,
                orientation="right",
                source_dataset=meta.source_dataset,
                source_url=meta.source_url,
                license_status=meta.license_status,
                provenance_verified=meta.provenance_verified,
                duplicate_group_id=meta.duplicate_group_id,
                features=features,
            )
        )
        if idx % 200 == 0 or idx == len(metadata_list):
            elapsed = time.perf_counter() - t_extract_start
            print(f"      Đã trích xuất {idx}/{len(metadata_list)} ảnh ({elapsed:.2f}s)")

    print(f"[3/4] Đang lưu dữ liệu vào CSDL SQLite: {args.db}")
    t_db_start = time.perf_counter()
    with BirdDatabaseManager(args.db) as db:
        db.initialize_schema()
        inserted_ids = db.add_bird_images_batch(records, overwrite=True)
        stats = db.get_database_stats()
        species_list = db.get_all_species()

    t_db_elapsed = time.perf_counter() - t_db_start
    total_elapsed = time.perf_counter() - t0

    print(f"      Đã ghi {len(inserted_ids)} bản ghi ảnh + 4 bảng đặc trưng trong {t_db_elapsed:.2f}s.")
    print(f"[4/4] HOÀN TẤT (Tổng thời gian: {total_elapsed:.2f}s)")
    print("-" * 72)
    print(f"File CSDL           : {stats['db_path']} ({stats['db_size_kb']} KB)")
    print(f"Toàn vẹn 4 đặc trưng: {'ĐẠT (100%)' if stats['is_integrity_complete'] else 'LỖI'}")
    for tbl, cnt in stats["table_counts"].items():
        print(f"  - Bảng {tbl:<20}: {cnt} bản ghi")

    gs = stats["glcm_stats"]
    print(
        f"Thống kê GLCM (32 mức, d=1..3, 4 hướng):\n"
        f"  - Contrast      : min={gs['contrast_min']}, avg={gs['contrast_avg']}, max={gs['contrast_max']}\n"
        f"  - Dissimilarity : avg={gs['dissimilarity_avg']}\n"
        f"  - Homogeneity   : avg={gs['homogeneity_avg']}\n"
        f"  - ASM / Energy  : avg_asm={gs['asm_avg']}, avg_energy={gs['energy_avg']}\n"
        f"  - Correlation   : avg={gs['correlation_avg']}"
    )
    print(f"\nTổng số loài chim đã lưu: {len(species_list)} loài (hiển thị 15 loài có nhiều ảnh nhất):")
    top_species = sorted(species_list, key=lambda s: (-s["image_count"], s["species_name"]))[:15]
    for sp in top_species:
        print(
            f"  - [{sp['species_id']:3d}] {str(sp['species_code']):<34} | "
            f"{sp['image_count']:3d} ảnh | avg Contrast={sp['avg_glcm_contrast']}, "
            f"avg Homogeneity={sp['avg_glcm_homogeneity']}"
        )


if __name__ == "__main__":
    main()
