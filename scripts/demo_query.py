"""Script minh họa và kiểm tra chức năng truy xuất ảnh cùng 4 đặc trưng từ CSDL."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DB_PATH
from src.db_manager import BirdDatabaseManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo truy xuất dữ liệu từ CSDL ảnh chim.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    with BirdDatabaseManager(args.db) as db:
        print("=" * 72)
        print("1. THỐNG KÊ TỔNG QUAN & KIỂM TRA TOÀN VẸN CSDL")
        print("=" * 72)
        stats = db.get_database_stats()
        print(f"Đường dẫn CSDL : {stats['db_path']} ({stats['db_size_kb']} KB)")
        print(f"Toàn vẹn dữ liệu: {stats['is_integrity_complete']}")
        for tbl, cnt in stats["table_counts"].items():
            print(f"  - {tbl:<20}: {cnt} bản ghi")

        print("\n" + "=" * 72)
        print("2. TRUY XUẤT CHI TIẾT 1 ẢNH ĐẦU TIÊN TRONG CSDL (image_id = 1)")
        print("=" * 72)
        rec = db.get_image_by_id(1)
        if rec is None:
            print("CSDL chưa có dữ liệu ảnh!")
            return
        print(f"Image ID     : {rec.image_id} (CUB ID: {rec.cub_image_id})")
        print(f"Tên file     : {rec.file_name}")
        print(f"Tên loài     : {rec.species_name} ({rec.species_code})")
        print(f"Đường dẫn    : {rec.image_path}")
        print(f"Kích thước   : {rec.width}x{rec.height} ({rec.file_format}), hướng={rec.orientation}")
        print(f"Nguồn/Bản quyền: {rec.source_dataset} | {rec.license_status}")
        print(
            f"[HSV]        : dim={rec.features.hsv.vector_dim}, sum={rec.features.hsv.histogram.sum():.6f}, "
            f"dominant_hue={rec.features.hsv.dominant_hue}, "
            f"mean_HSV=({rec.features.hsv.mean_h}, {rec.features.hsv.mean_s}, {rec.features.hsv.mean_v})"
        )
        print(
            f"[LBP]        : dim={rec.features.lbp.vector_dim} (P={rec.features.lbp.neighbors_p}, "
            f"R={rec.features.lbp.radius_r}, {rec.features.lbp.method}), "
            f"sum={rec.features.lbp.histogram.sum():.6f}, "
            f"entropy={rec.features.lbp.texture_entropy}, energy={rec.features.lbp.texture_energy}"
        )
        hu_str = ", ".join(f"{v:.3f}" for v in rec.features.hu_moments.log_moments)
        print(
            f"[Hu Moments] : log_hu=[{hu_str}], "
            f"area={rec.features.hu_moments.contour_area}, aspect_ratio={rec.features.hu_moments.aspect_ratio}"
        )
        g = rec.features.glcm
        print(
            f"[GLCM]       : dim={g.vector_dim} (levels={g.levels}, d={g.distances}, angles={g.angles_deg})\n"
            f"               contrast={g.contrast:.4f}, dissimilarity={g.dissimilarity:.4f}, "
            f"homogeneity={g.homogeneity:.4f}, asm={g.asm:.4f}, energy={g.energy:.4f}, "
            f"correlation={g.correlation:.4f}"
        )

        print("\n" + "=" * 72)
        print("3. TRUY XUẤT DANH SÁCH ẢNH THEO TÊN LOÀI (chứa 'Blackbird')")
        print("=" * 72)
        species_imgs = db.get_images_by_species("Blackbird")
        print(f"Tìm thấy {len(species_imgs)} ảnh thuộc nhóm loài 'Blackbird'. 5 ảnh đầu tiên:")
        for item in species_imgs[:5]:
            print(
                f"  - ID={item.image_id:4d} | {item.file_name:<38} | {item.species_name:<26} | "
                f"Contrast={item.features.glcm.contrast:.4f}, Homog={item.features.glcm.homogeneity:.4f}"
            )

        print("\n" + "=" * 72)
        print("4. TRUY XUẤT LỌC THEO ĐỘ TƯƠNG PHẢN GLCM (Contrast trong [5.0, 15.0])")
        print("=" * 72)
        filtered = db.filter_by_glcm_contrast(5.0, 15.0)
        print(f"Tìm thấy {len(filtered)} ảnh. 5 ảnh mẫu:")
        for item in filtered[:5]:
            print(
                f"  - ID={item.image_id:4d} | {item.file_name:<38} | {item.species_name:<26} | "
                f"Contrast={item.features.glcm.contrast:.4f}, Energy={item.features.glcm.energy:.4f}"
            )

        print("\n" + "=" * 72)
        print("5. TRUY XUẤT TOÀN BỘ MA TRẬN ĐẶC TRƯNG NUMPY (PHỤC VỤ TÌM KIẾM CBIR)")
        print("=" * 72)
        t0 = time.perf_counter()
        mats = db.get_feature_matrices()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(f"Thời gian tải toàn bộ 4 ma trận đặc trưng của {len(mats['image_ids'])} ảnh: {elapsed_ms:.2f} ms")
        print(f"  - HSV matrix shape        : {mats['hsv'].shape} (dtype={mats['hsv'].dtype})")
        print(f"  - LBP matrix shape        : {mats['lbp'].shape} (dtype={mats['lbp'].dtype})")
        print(f"  - Hu Moments matrix shape : {mats['hu_moments'].shape} (dtype={mats['hu_moments'].dtype})")
        print(f"  - GLCM matrix shape       : {mats['glcm'].shape} (dtype={mats['glcm'].dtype})")
        print(
            f"  - Kiểm tra không có NaN/Inf: "
            f"HSV={np.all(np.isfinite(mats['hsv']))}, "
            f"LBP={np.all(np.isfinite(mats['lbp']))}, "
            f"Hu={np.all(np.isfinite(mats['hu_moments']))}, "
            f"GLCM={np.all(np.isfinite(mats['glcm']))}"
        )


if __name__ == "__main__":
    main()
