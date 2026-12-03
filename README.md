# Hệ Cơ Sở Dữ Liệu Lưu Trữ và Tìm Kiếm Ảnh Chim (Bird CBIR)

Kho lưu trữ tổng hợp mã nguồn, cơ sở dữ liệu đặc trưng và hồ sơ kiểm định tích hợp của **Nhóm 04 – Lớp 01**, môn học **Hệ Cơ sở dữ liệu đa phương tiện** — Học viện Công nghệ Bưu chính Viễn thông (PTIT).

- **Giảng viên hướng dẫn**: TS. Nguyễn Đình Hóa
- **Bộ dữ liệu gốc**: Caltech-UCSD Birds-200-2011 (CUB-200-2011) — chuẩn hóa 1.000 ảnh chim đậu tĩnh (`320×240` pixel, 178 loài, góc chụp ngang thân, 100% hướng đầu sang phải)

## Thành viên nhóm & Phân công mô-đun

| Thành viên | Mã sinh viên | Phần phụ trách | Thư mục trong kho |
|---|---|---|---|
| **Nguyễn Văn Tiến Minh** | `B23DCCN560` | Trích xuất 4 nhóm đặc trưng đa phương tiện 200D (`HSV 128`, `LBP 59`, `Hu Moments 7`, `GLCM 6`) | [`01_feature_extraction_Minh/`](01_feature_extraction_Minh/) |
| **Hoàng Phúc Vũ Trụ** | `B23DCCN852` | Thiết kế & xây dựng hệ CSDL SQLite 3 (`bird_database.db`, 6 bảng chuẩn hóa 3NF, CRUD, kiểm định chỉ đọc) | [`02_database_Tru/`](02_database_Tru/) |
| **Trần Trung Kiên** | `B23DCCN470` | Hệ thống tìm kiếm ảnh tương đồng Top 5 (`Bird_CBIR`), giao diện Streamlit & đánh giá thực nghiệm | [`03_retrieval_system_Kien/`](03_retrieval_system_Kien/) |

## Cấu trúc kho lưu trữ

```text
Bird_CBIR_Nhom04/
├── 01_feature_extraction_Minh/   # Pipeline tiền xử lý, trích xuất 4 đặc trưng 200D & output/features.csv
├── 02_database_Tru/              # Lược đồ SQLite (sql/schema.sql), BirdDatabaseManager, data/bird_database.db & tests
├── 03_retrieval_system_Kien/     # Hệ thống truy vấn Bird_CBIR, tính độ tương đồng, Streamlit UI & evaluation scripts
├── docs_and_handoff/             # Đặc tả thống nhất FeatureSpec, manifest nguồn/bản quyền & báo cáo kiểm định tích hợp
└── README.md
```

## Thông số kỹ thuật cốt lõi đã đồng bộ

- **Vector đặc trưng tổng hợp (200 chiều `float32`)**:
  - `HSV Color Histogram`: 128 chiều (`8 × 4 × 4`, chuẩn hóa L1 trên vùng mặt nạ chim)
  - `Uniform LBP Texture`: 59 chiều (`P = 8, R = 1`, chuẩn hóa L1)
  - `Hu Moments Shape`: 7 chiều (biến đổi logarithm bảo toàn dấu `-sign(h) * log10(|h|)`)
  - `GLCM Texture`: 6 chiều (`32` mức xám, khoảng cách `1, 2, 3`, 4 hướng `0°, 45°, 90°, 135°`: Contrast, Dissimilarity, Homogeneity, ASM, Energy, Correlation)
- **CSDL SQLite 3 (`02_database_Tru/data/bird_database.db`)**:
  - Dung lượng: `4.140 KB` (`SHA-256: 33346c12689e464dcc38664ab30837274bcd5a8f016bf37e9b6d53c61eb9149d`)
  - 6 bảng quan hệ: `species` (178), `images` (1.000), `feature_hsv` (1.000), `feature_lbp` (1.000), `feature_hu_moments` (1.000), `feature_glcm` (1.000)
  - Đối chiếu vector 200D giữa `features.csv` và SQLite khớp 1.000/1.000 ảnh (`max_abs_diff = 0.0`).

## Kiểm thử nhanh

### 1. Kiểm định CSDL ở chế độ chỉ đọc & truy xuất mẫu
```powershell
cd 02_database_Tru
python scripts/verify_db.py
python scripts/demo_query.py
python -m unittest discover -s tests -v
```

### 2. Chạy kiểm thử & giao diện tìm kiếm Bird_CBIR (chế độ MOCK)
```powershell
cd 03_retrieval_system_Kien
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[real,ui,dev]"
.\.venv\Scripts\python.exe -m pytest tests
.\.venv\Scripts\python.exe -m streamlit run src/bird_cbir/app.py
```

## Kho nguồn thành phần trước khi tổng hợp
- Trích xuất đặc trưng (Minh): https://github.com/MinhNVT61/BirdFeatureExtraction (commit `6317ba4`)
- Cơ sở dữ liệu SQLite (Trụ): https://github.com/hoangtru-coder/CSDLDPT (commit `f9f3d0d`)
