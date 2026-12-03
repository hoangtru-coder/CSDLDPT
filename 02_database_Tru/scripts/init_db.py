"""Script khởi tạo cấu trúc CSDL SQLite từ sql/schema.sql."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_DB_PATH
from src.db_manager import BirdDatabaseManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Khởi tạo cấu trúc CSDL ảnh chim (SQLite).")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Đường dẫn file SQLite DB (mặc định: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Xóa file CSDL cũ (nếu có) trước khi khởi tạo mới.",
    )
    args = parser.parse_args()

    if args.reset and args.db.exists():
        args.db.unlink()
        print(f"Đã xóa CSDL cũ: {args.db}")

    with BirdDatabaseManager(args.db) as db:
        db.initialize_schema()
        stats = db.get_database_stats()

    print(f"Khởi tạo CSDL thành công tại: {stats['db_path']}")
    print("Số bản ghi hiện tại theo bảng:")
    for tbl, cnt in stats["table_counts"].items():
        print(f"  - {tbl:<20}: {cnt}")


if __name__ == "__main__":
    main()
