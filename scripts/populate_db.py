"""Script nạp toàn bộ 1000 ảnh chim từ Processed_Birds & trích xuất 4 đặc trưng vào CSDL."""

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
    DEFAULT_PROCESSED_DIR,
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
        description="Trích xuất 4 đặc trưng (HSV, LBP, Hu Moments, Beak/Head Ratio) và nạp 1000 ảnh chim vào CSDL."
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--cub-dir", type=Path, default=DEFAULT_CUB_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--reset", action="store_true", help="Tạo mới hoàn toàn file CSDL.")
    args = parser.parse_args()

    if args.reset and args.db.exists():
        args.db.unlink()

    t0 = time.perf_counter()
    print(f"[1/4] Đang đọc metadata từ CUB_200_2011: {args.cub_dir}")
    metadata_list = load_processed_birds_metadata(
        processed_dir=args.processed_dir,
        cub_dir=args.cub_dir,
        max_images=args.limit,
    )
    print(f"      Đã ánh xạ thành công {len(metadata_list)} ảnh trong {args.processed_dir}")

    print("[2/4] Đang trích xuất 4 đặc trưng (HSV, LBP, Hu Moments, Beak/Head Ratio)...")
    extractor = BirdFeatureExtractor(
        hsv_bins=HSV_BINS,
        lbp_neighbors_p=LBP_NEIGHBORS_P,
        lbp_radius_r=LBP_RADIUS_R,
    )

    records = []
    t_extract_start = time.perf_counter()
    for idx, meta in enumerate(metadata_list, start=1):
        features, (width, height) = extractor.extract_all(
            image_path=meta.disk_path,
            cub_parts=meta.parts,
            cub_bbox=meta.bbox,
        )
        records.append(
            BirdImageRecord(
                file_name=meta.file_name,
                image_path=meta.image_path,  # Đường dẫn tương đối: Processed_Birds/bird_i.jpg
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
    print("-" * 68)
    print(f"File CSDL          : {stats['db_path']} ({stats['db_size_kb']} KB)")
    print(f"Toàn vẹn 4 đặc trưng: {'ĐẠT (100%)' if stats['is_integrity_complete'] else 'LỖI'}")
    for tbl, cnt in stats["table_counts"].items():
        print(f"  - Bảng {tbl:<20}: {cnt} bản ghi")
    bhr = stats["beak_head_ratio_stats"]
    print(
        f"Thống kê Beak/Head Ratio: min={bhr['min']}, avg={bhr['avg']}, max={bhr['max']} "
        f"(cub_keypoints={bhr['cub_keypoints_count']}, contour_heuristic={bhr['contour_heuristic_count']})"
    )
    print(f"\nDanh sách {len(species_list)} loài chim đã lưu:")
    for sp in species_list:
        print(
            f"  - [{sp['species_id']:2d}] {sp['species_code']:<32} | "
            f"{sp['image_count']:3d} ảnh | avg Beak/Head = {sp['avg_beak_head_ratio']}"
        )


if __name__ == "__main__":
    main()
