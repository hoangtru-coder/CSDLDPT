"""Script kiểm định tự động snapshot SQLite phục vụ nghiệm thu nhóm.

Kiểm tra và xuất đầy đủ:
- SHA-256 và dung lượng file CSDL SQLite
- PRAGMA integrity_check & PRAGMA foreign_key_check
- Số lượng bản ghi trên cả 6 bảng (species, images, 4 bảng đặc trưng)
- Đường dẫn tương đối portable (không chứa đường dẫn tuyệt đối)
- Độ đầy đủ mapping ảnh-ID-nhãn-nguồn-quyền sử dụng và thống kê duplicate_group_id
- Độ đầy đủ, kích thước, chuẩn hóa và tính hợp lệ số học (không NaN/Inf) của 4 vector đặc trưng
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DB_PATH
from src.db_manager import BirdDatabaseManager


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kiểm định toàn vẹn SQLite, khóa ngoại, SHA-256, nguồn/bản quyền và 4 vector đặc trưng."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Đường dẫn file SQLite DB cần kiểm định (mặc định: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--json",
        dest="json_out",
        type=Path,
        default=None,
        help="Tùy chọn: xuất toàn bộ báo cáo kiểm định ra file JSON.",
    )
    args = parser.parse_args()

    if not args.db.exists():
        print(f"[LỖI] Không tìm thấy file CSDL: {args.db}", file=sys.stderr)
        sys.exit(1)

    with BirdDatabaseManager(args.db) as db:
        report = db.verify_database()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 76)
    print("BÁO CÁO KIỂM ĐỊNH SNAPSHOT CSDL SQLITE (BIRD CBIR)")
    print("=" * 76)
    print(f"File CSDL                 : {report['db_path']}")
    print(f"Dung lượng                : {report['db_size_kb']} KB ({report['db_size_bytes']} bytes)")
    print(f"SHA-256                   : {report['sha256']}")
    print(f"PRAGMA integrity_check    : {', '.join(report['pragma_integrity_check'])}")
    print(f"PRAGMA foreign_key_check  : {report['pragma_foreign_key_check_errors']} lỗi")

    print("\n1. Số lượng bản ghi theo bảng:")
    for tbl, cnt in report["table_counts"].items():
        print(f"   - {tbl:<20}: {cnt}")
    print(f"   => Đồng bộ 1-1 ảnh & 4 bảng đặc trưng: {'ĐẠT' if report['is_table_counts_complete'] else 'LỖI'}")

    p = report["paths"]
    print("\n2. Kiểm tra đường dẫn ảnh:")
    print(f"   - Đường dẫn tương đối  : {p['relative_paths']}/{p['total']}")
    print(f"   - Đường dẫn tuyệt đối  : {p['absolute_paths']}/{p['total']}")
    print(f"   - Ví dụ đường dẫn      : {p['sample_path']}")

    pr = report["provenance_and_rights"]
    print("\n3. Mapping ảnh - ID - nhãn - nguồn - quyền sử dụng & near-duplicate:")
    print(f"   - Có mã ảnh CUB (cub_image_id)     : {pr['with_cub_id']}/{pr['total']}")
    print(f"   - Có đường dẫn gốc (orig_rel_path) : {pr['with_orig_rel_path']}/{pr['total']}")
    print(f"   - Có nguồn dữ liệu (source_dataset): {pr['with_source_dataset']}/{pr['total']}")
    print(f"   - Có URL nguồn (source_url)        : {pr['with_source_url']}/{pr['total']}")
    print(f"   - Có quyền sử dụng (license_status): {pr['with_license_status']}/{pr['total']}")
    print(f"   - Thuộc nhóm gần trùng (có mã)     : {pr['in_duplicate_group']}/{pr['total']}")
    print(f"   - Ảnh độc lập (không có nhóm trùng): {pr['independent_no_group']}/{pr['total']}")

    print("\n4. Độ đầy đủ & tính hợp lệ 4 vector đặc trưng:")
    for name, info in report["vectors"].items():
        status = "ĐẠT" if info["valid"] else "LỖI"
        print(f"   - {name:<12}: shape={tuple(info['shape'])} | hợp lệ (hữu hạn & chuẩn hóa)={status}")

    print("-" * 76)
    overall = "ĐẠT 100%" if report["all_checks_passed"] else "KHÔNG ĐẠT"
    print(f"KẾT LUẬN TỔNG THỂ: {overall}")
    if args.json_out is not None:
        print(f"Đã xuất báo cáo JSON tại: {args.json_out}")

    if not report["all_checks_passed"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
