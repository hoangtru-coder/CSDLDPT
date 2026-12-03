"""Script kiểm định tự động snapshot SQLite ở chế độ CHỈ ĐỌC (mode=ro, query_only=ON).

Kiểm tra và xuất đầy đủ:
- Xác nhận kết nối chỉ đọc (mode=ro, PRAGMA query_only=ON) và SHA-256 không đổi trước/sau kiểm tra
- PRAGMA integrity_check & PRAGMA foreign_key_check
- Số lượng bản ghi đồng bộ trên cả 6 bảng (species, images, 4 bảng đặc trưng)
- Đường dẫn tương đối portable (không chứa đường dẫn tuyệt đối)
- Mapping ảnh-ID-nhãn-nguồn-quyền sử dụng ĐÃ XÁC MINH từ manifest (`provenance_verified=1`,
  không tự điền mặc định CUB/Caltech)
- Thống kê `duplicate_group_id` trong DB (không tự đồng nhất NULL là "đã kiểm soát near-duplicate"
  trừ khi truyền thêm `--gallery-manifest` và `--excluded-duplicates` để đối chiếu chéo)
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
        description="Kiểm định chỉ đọc snapshot SQLite (SHA-256, PRAGMA integrity/FK, nguồn/bản quyền, vector)."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Đường dẫn file SQLite DB cần kiểm định (mặc định: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--gallery-manifest",
        type=Path,
        default=None,
        help="Tùy chọn: đối chiếu chéo toàn bộ nguồn/bản quyền/duplicate_group_id với gallery_manifest.csv.",
    )
    parser.add_argument(
        "--excluded-duplicates",
        type=Path,
        default=None,
        help="Tùy chọn: xác minh không có ảnh bị loại trùng nào trong excluded_duplicates.csv lọt vào DB.",
    )
    parser.add_argument(
        "--features-csv",
        type=Path,
        default=None,
        help="Tùy chọn: đối chiếu 1.000 ảnh × 200 chiều (thứ tự cột, NaN/Inf, sai số) với output/features.csv.",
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

    with BirdDatabaseManager(args.db, read_only=True) as db:
        report = db.verify_database(
            gallery_manifest=args.gallery_manifest,
            excluded_duplicates=args.excluded_duplicates,
            features_csv=args.features_csv,
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print("BÁO CÁO KIỂM ĐỊNH CHỈ ĐỌC SNAPSHOT CSDL SQLITE (BIRD CBIR)")
    print("=" * 78)
    print(f"File CSDL                 : {report['db_path']}")
    print(f"Dung lượng                : {report['db_size_kb']} KB ({report['db_size_bytes']} bytes)")
    print(
        f"Chế độ mở kết nối         : read_only={report['opened_read_only']} "
        f"(URI mode=ro, PRAGMA query_only={report['pragma_query_only']})"
    )
    print(f"SHA-256                   : {report['sha256']}")
    print(f"SHA-256 bất biến sau check: {'ĐẠT' if report['sha256_unchanged_after_check'] else 'LỖI'}")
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
    print("\n3. Mapping ảnh - ID - nhãn - nguồn - quyền sử dụng (chỉ tính bản ghi xác minh từ manifest):")
    print(f"   - Có mã ảnh CUB (cub_image_id)     : {pr['with_cub_id']}/{pr['total']}")
    print(f"   - Có đường dẫn gốc (orig_rel_path) : {pr['with_orig_rel_path']}/{pr['total']}")
    print(f"   - Có nguồn dữ liệu (source_dataset): {pr['with_source_dataset']}/{pr['total']}")
    print(f"   - Có URL nguồn (source_url)        : {pr['with_source_url']}/{pr['total']}")
    print(f"   - Có quyền sử dụng (license_status): {pr['with_license_status']}/{pr['total']}")
    print(f"   - Đã xác minh từ manifest (=1)     : {pr['with_verified_provenance']}/{pr['total']}")

    dup = report["duplicate_group_metadata"]
    print("\n4. Thông tin cột duplicate_group_id lưu trong DB (KHÔNG thay thế kiểm định near-duplicate):")
    print(f"   - Có gắn mã duplicate_group_id     : {dup['with_duplicate_group_id']}/{pr['total']}")
    print(f"   - Không gắn mã (NULL/trống)        : {dup['without_duplicate_group_id']}/{pr['total']}")
    print(f"   - Xung đột cùng mã nhóm trong DB   : {len(dup['duplicate_group_id_collisions_in_db'])}")
    print(f"   - Lưu ý phạm vi                    : {dup['note']}")

    mc = report["manifest_cross_check"]
    print("\n5. Đối chiếu chéo với manifest bên ngoài (tùy chọn):")
    if not mc["gallery_manifest_checked"] and not mc["excluded_duplicates_checked"]:
        print("   - Chưa chạy (truyền --gallery-manifest và --excluded-duplicates để đối chiếu chéo).")
    else:
        if mc["gallery_manifest_checked"]:
            print(
                f"   - gallery_manifest.csv : rows={mc['gallery_manifest_rows']}, "
                f"missing={mc['missing_in_manifest']}, mismatch_prov={mc['mismatched_provenance']}, "
                f"mismatch_dup_id={mc['mismatched_duplicate_group_id']}"
            )
        if mc["excluded_duplicates_checked"]:
            print(
                f"   - excluded_duplicates.csv : rows={mc['excluded_duplicates_rows']}, "
                f"leaked_into_db={mc['leaked_excluded_count']}"
            )
        print(f"   => Kết quả đối chiếu manifest: {'ĐẠT' if mc['passed'] else 'LỖI'}")

    print("\n6. Độ đầy đủ & tính hợp lệ 4 vector đặc trưng (200D = HSV 128 + LBP 59 + Hu 7 + GLCM 6):")
    for name, info in report["vectors"].items():
        status = "ĐẠT" if info["valid"] else "LỖI"
        print(f"   - {name:<12}: shape={tuple(info['shape'])} | hợp lệ (hữu hạn & chuẩn hóa)={status}")

    cp = report["csv_parity_check"]
    print("\n7. Đối chiếu chéo 200 chiều giữa SQLite và features.csv (A06, A08):")
    if not cp["checked"]:
        print("   - Chưa chạy (truyền --features-csv <path/to/features.csv> để đối chiếu 200D).")
    else:
        diffs = cp["max_abs_diff"]
        print(
            f"   - CSV rows={cp['csv_rows']}, cols={cp['csv_columns']}, "
            f"đúng thứ tự 200D={cp['header_exact_200d_order']}, NaN/Inf rows={cp['csv_non_finite_rows']}"
        )
        print(
            f"   - Max abs diff: HSV={diffs['hsv']}, LBP={diffs['lbp']}, "
            f"Hu={diffs['hu_moments']}, GLCM={diffs['glcm']}"
        )
        print(
            f"   - Khớp bit-for-bit 200D: {cp['exact_bit_for_bit_200d_matches']}/{report['table_counts']['images']} "
            f"| Kết quả: {'ĐẠT' if cp['passed'] else 'LỖI'}"
        )

    print("-" * 78)
    print(f"KẾT LUẬN TẦNG CSDL (integrity/FK/path/provenance/vector): {'ĐẠT' if report['db_checks_passed'] else 'KHÔNG ĐẠT'}")
    print(
        f"XÁC MINH NEAR-DUPLICATE QUA MANIFEST                   : "
        f"{'ĐÃ ĐỐI CHIẾU & ĐẠT' if report['near_duplicate_verified_against_manifest'] else 'CHƯA ĐỐI CHIẾU (ngoài phạm vi DB-only)'}"
    )
    if cp["checked"]:
        print(f"ĐỐI CHIẾU 200D VỚI FEATURES.CSV                        : {'ĐẠT' if cp['passed'] else 'KHÔNG ĐẠT'}")
    if args.json_out is not None:
        print(f"Đã xuất báo cáo JSON tại: {args.json_out}")

    manifest_failed = mc["passed"] is False
    csv_failed = cp["passed"] is False
    if (not report["db_checks_passed"]) or manifest_failed or csv_failed:
        sys.exit(2)


if __name__ == "__main__":
    main()
