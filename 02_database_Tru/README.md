# Hệ Cơ Sở Dữ Liệu Lưu Trữ Ảnh Chim và 4 Đặc Trưng Đa Phương Tiện

Dự án xây dựng hoàn chỉnh tầng Cơ Sở Dữ Liệu (SQLite 3 + Python) cho bài tập lớn môn **Hệ Cơ Sở Dữ Liệu Đa Phương Tiện** — Đề tài: *Xây dựng hệ CSDL lưu trữ và tìm kiếm ảnh chim*, sử dụng bộ ảnh chim đậu `Filtered_Perched_Birds_Final_1000` (**1.000 ảnh chuẩn hóa 320×240**, chụp ngang thân, hướng đầu sang phải, **178 loài** tuyển chọn từ `CUB-200-2011`), tuân thủ đúng 4 nhóm đặc trưng trong báo cáo: **HSV Color Histogram**, **LBP Texture**, **Hu Moments** và **GLCM Texture**.

---

## 1. Cấu trúc thư mục dự án

```text
bird_cbir_db/
├── FeatureSpec.md             # Đặc tả đặc trưng 200D chính thức đồng bộ với MinhNVT61/BirdFeatureExtraction (@ 0fa4c2a)
├── config.py                  # Cấu hình đường dẫn dataset, file CSDL và tham số 4 đặc trưng
├── requirements.txt           # Danh sách thư viện Python cần thiết (numpy, opencv-python)
├── sql/
│   └── schema.sql             # Script DDL khởi tạo 6 bảng, ràng buộc, chỉ mục và view
├── src/
│   ├── models.py              # Dataclass: BirdImageRecord, HSVFeature, LBPFeature, HuMomentsFeature, GLCMFeature
│   ├── cub_metadata.py        # Đọc metadata từ Filtered_Perched_Birds_metadata.csv (1000 ảnh, 178 loài)
│   ├── feature_extractor.py   # Bộ trích xuất 4 đặc trưng (HSV, LBP, Hu Moments, GLCM)
│   └── db_manager.py          # Lớp BirdDatabaseManager (thêm, cập nhật, xóa, truy xuất, thống kê)
├── scripts/
│   ├── init_db.py             # Khởi tạo file CSDL trống từ schema.sql
│   ├── populate_db.py         # Trích xuất 4 đặc trưng và nạp toàn bộ 1.000 ảnh vào CSDL
│   ├── demo_query.py          # Minh họa truy xuất ảnh, lọc đặc trưng và tải ma trận NumPy
│   └── verify_db.py           # Kiểm định tự động SHA-256, PRAGMA integrity/FK, nguồn/bản quyền & vector
├── tests/
│   └── test_database.py       # Bộ 8 bài kiểm thử tự động (CRUD, GLCM, ràng buộc, toàn vẹn 1.000 ảnh)
└── data/
    └── bird_database.db       # File CSDL SQLite hoàn chỉnh (1.000 ảnh, 178 loài, đủ 4 đặc trưng)
```

---

## 2. Thiết kế cấu trúc CSDL (6 bảng + 1 View)

```mermaid
erDiagram
    species ||--o{ images : "1 loài có nhiều ảnh"
    images ||--|| feature_hsv : "1-1 đặc trưng màu sắc"
    images ||--|| feature_lbp : "1-1 đặc trưng kết cấu LBP"
    images ||--|| feature_hu_moments : "1-1 đặc trưng hình dạng"
    images ||--|| feature_glcm : "1-1 đặc trưng kết cấu GLCM"

    species {
        INTEGER species_id PK
        INTEGER cub_class_id UK
        TEXT species_code UK
        TEXT species_name
        TEXT description
        TEXT created_at
    }

    images {
        INTEGER image_id PK
        INTEGER cub_image_id UK
        INTEGER species_id FK
        TEXT file_name
        TEXT image_path UK
        TEXT original_rel_path
        INTEGER width
        INTEGER height
        TEXT file_format
        INTEGER file_size_bytes
        TEXT orientation
        TEXT source_dataset
        TEXT source_url
        TEXT license_status
        INTEGER provenance_verified
        TEXT duplicate_group_id
        TEXT created_at
    }

    feature_hsv {
        INTEGER image_id PK,FK
        INTEGER h_bins
        INTEGER s_bins
        INTEGER v_bins
        INTEGER vector_dim
        BLOB histogram_blob
        TEXT histogram_json
        REAL dominant_hue
        REAL mean_h
        REAL mean_s
        REAL mean_v
        INTEGER is_normalized
        TEXT extracted_at
    }

    feature_lbp {
        INTEGER image_id PK,FK
        INTEGER neighbors_p
        REAL radius_r
        TEXT method
        INTEGER vector_dim
        BLOB histogram_blob
        TEXT histogram_json
        REAL texture_entropy
        REAL texture_energy
        TEXT extracted_at
    }

    feature_hu_moments {
        INTEGER image_id PK,FK
        REAL hu1
        REAL hu2
        REAL hu3
        REAL hu4
        REAL hu5
        REAL hu6
        REAL hu7
        TEXT raw_hu_json
        BLOB vector_blob
        REAL contour_area
        REAL aspect_ratio
        TEXT extracted_at
    }

    feature_glcm {
        INTEGER image_id PK,FK
        INTEGER levels
        TEXT distances_json
        TEXT angles_deg_json
        INTEGER vector_dim
        REAL contrast
        REAL dissimilarity
        REAL homogeneity
        REAL asm
        REAL energy
        REAL correlation
        BLOB vector_blob
        TEXT vector_json
        TEXT extracted_at
    }
```

### Tóm tắt 4 bảng đặc trưng

| Bảng | Đặc trưng | Kích thước / Kiểu lưu trữ | Ghi chú kỹ thuật theo báo cáo |
| :--- | :--- | :--- | :--- |
| `feature_hsv` | Color Histogram (HSV) | 128 chiều (`8×4×4`), `BLOB` float32 + `JSON` | Ưu tiên vùng đối tượng chim, chuẩn hóa L1 ($\sum \hat{H}(b)=1$) |
| `feature_lbp` | Texture Feature (LBP) | 59 chiều (`P=8, R=1, uniform`), `BLOB` float32 + `JSON` | Tính theo $LBP_{8,1} = \sum_{p=0}^7 s(g_p - g_c)2^p$, lưu thêm `entropy` & `energy` |
| `feature_hu_moments` | Shape Feature (Hu Moments) | 7 giá trị (`hu1..hu7`), `BLOB` float32 + `raw_hu_json` | Biến đổi log bảo toàn dấu $-\operatorname{sign}(h_i)\log_{10}(\|h_i\|)$ ($\varepsilon=10^{-30}$) trên mask nhị phân 0/1 (khớp 100% `MinhNVT61/BirdFeatureExtraction @ 0fa4c2a`) |
| `feature_glcm` | Texture Features (GLCM) | 6 chiều (`contrast`, `dissimilarity`, `homogeneity`, `asm`, `energy`, `correlation`), `BLOB` float32 + `JSON` | Lượng tử hóa 32 mức xám; khoảng cách $d \in \{1, 2, 3\}$; 4 hướng $0^\circ, 45^\circ, 90^\circ, 135^\circ$; lấy trung bình trên 12 ma trận GLCM |

---

## 3. Hướng dẫn chạy

### Cài đặt thư viện
```powershell
pip install -r requirements.txt
```

### Khởi tạo CSDL trống
```powershell
python scripts/init_db.py --reset
```

### Nạp toàn bộ 1.000 ảnh & trích xuất 4 đặc trưng vào CSDL
```powershell
python scripts/populate_db.py --reset
```

### Demo truy xuất dữ liệu
```powershell
python scripts/demo_query.py
```

### Kiểm định chỉ đọc snapshot CSDL (mode=ro, SHA-256, PRAGMA integrity/FK, nguồn/bản quyền & đối chiếu manifest)
```powershell
# Kiểm định chỉ đọc tầng CSDL
python scripts/verify_db.py

# Kiểm định chỉ đọc + đối chiếu chéo với manifest & output/features.csv (200D)
python scripts/verify_db.py --gallery-manifest path\to\gallery_manifest.csv --excluded-duplicates path\to\excluded_duplicates.csv --features-csv path\to\features.csv
```

### Chạy bộ kiểm thử tự động (Unit & Integration Tests)
```powershell
python -m unittest discover -s tests -v
```

---

## 4. Ví dụ tích hợp API cho module tìm kiếm ảnh tương đồng (Bước 4)

> **Lưu ý khi chia sẻ `bird_database.db` sang máy thành viên khác trong nhóm:**
> Cột `images.image_path` đã được lưu dưới dạng **đường dẫn tương đối** (ví dụ `Filtered_Perched_Birds/bird_0001_Red_winged_Blackbird.jpg`). Khi hiển thị ảnh trên giao diện, chỉ cần ghép với thư mục chứa dữ liệu trên máy người dùng bằng `BirdDatabaseManager.resolve_image_path(image_path, dataset_root)`.

```python
from src.db_manager import BirdDatabaseManager

DATASET_ROOT = r"D:\MyFolder\BirdDataset"  # Thư mục chứa Filtered_Perched_Birds trên máy của bạn

with BirdDatabaseManager() as db:
    # 1. Truy xuất chi tiết 1 ảnh kèm 4 đặc trưng chính (HSV, LBP, Hu Moments, GLCM)
    bird = db.get_image_by_id(1)
    full_img_path = db.resolve_image_path(bird.image_path, DATASET_ROOT)
    print(bird.species_name, bird.image_path, "->", full_img_path)
    print("GLCM 6D vector:", bird.features.glcm.vector)

    # 2. Thêm nhanh 1 ảnh mới (tự động trích xuất 4 đặc trưng, lưu đường dẫn tương đối)
    # new_id = db.add_bird_image_from_path("path/to/Filtered_Perched_Birds/new_bird.jpg", species_name="Cardinal")

    # 3. Tải toàn bộ 4 ma trận đặc trưng của 1.000 ảnh để tính độ tương đồng Top-5
    mats = db.get_feature_matrices()
    hsv_matrix = mats["hsv"]               # shape (1000, 128)
    lbp_matrix = mats["lbp"]               # shape (1000, 59)
    hu_matrix = mats["hu_moments"]         # shape (1000, 7)
    glcm_matrix = mats["glcm"]             # shape (1000, 6)
```
