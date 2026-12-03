# Bird Feature Extraction Specification (FeatureSpec)

Đặc tả trích xuất đặc trưng chính thức dùng chung giữa **CSDL SQLite (Trụ — `hoangtru-coder/CSDLDPT`)**, **Pipeline trích xuất CSV (Minh — `MinhNVT61/BirdFeatureExtraction`)** và **Hệ thống tìm kiếm (`Bird_CBIR`)**.

---

## 1. Tổng quan & Phiên bản khóa đồng bộ (A05, A07)
- **Bộ dữ liệu chuẩn:** `Filtered_Perched_Birds_Final_1000` (1.000 ảnh JPEG RGB `320×240`, 178 loài chim đậu, hướng đầu sang phải).
- **Vector đầu ra:** **200 chiều**, kiểu dữ liệu **`float32`**, không chứa `NaN`/`Inf`.
- **Commit khóa đối chiếu:**
  - `MinhNVT61/BirdFeatureExtraction`: `0fa4c2a` (`FeatureSpec.md`, `src/hu_feature.py`, `src/hsv_feature.py`, `src/lbp_feature.py`, `src/glcm_feature.py`, `src/mask_utils.py`, `output/features.csv`).
  - `hoangtru-coder/CSDLDPT`: `src/feature_extractor.py`, `data/bird_database.db`.

---

## 2. Quy trình tiền xử lý ảnh (A04)
1. Đọc ảnh đầu vào ở định dạng **3 kênh màu BGR** (`ndim == 3` và `shape[2] == 3`).
2. Cắt dải viền đen padding bằng `crop_black_padding(img_bgr, threshold=2.5)` (giữ nguyên ảnh nếu vùng còn lại `< 16×16`).
3. Tách mặt nạ nhị phân đối tượng chim `segment_bird_mask(roi_bgr)` (CIE-Lab border median background prior + Gaussian center prior + Otsu + morphology close/open + thành phần liên thông lớn nhất ưu tiên trung tâm; fallback ellipse bán trục `0.40w × 0.40h` nếu tỉ lệ tiền cảnh ngoài `[0.08, 0.95]`).
4. Dùng **cùng một cặp `(roi_bgr, bird_mask)`** cho toàn bộ 4 nhóm đặc trưng.

---

## 3. Đặc tả 4 nhóm đặc trưng (A01, A02, A03)

### 3.1. Color Histogram (HSV) — 128 chiều
- Chuyển `roi_bgr` từ BGR sang HSV (`cv2.COLOR_BGR2HSV`).
- Histogram 3D với số bin **`(8, 4, 4)`** trên miền `[0, 180) × [0, 256) × [0, 256)` → **128 chiều**.
- Chuẩn hóa L1: $\hat{H}(b) = H(b) / \sum H$ (tổng bằng `1.0`).
- **Quy tắc mask không hợp lệ:** Chỉ áp dụng `bird_mask` khi số pixel `> 0` đạt ít nhất `5%` diện tích `roi_bgr`; ngược lại fallback tính trên toàn `roi_bgr`.

### 3.2. Texture Feature (LBP) — 59 chiều
- Chuyển `roi_bgr` sang mức xám (`cv2.COLOR_BGR2GRAY`).
- Uniform Local Binary Patterns với **`P = 8`**, **`R = 1`**, 8 lân cận theo chiều kim đồng hồ từ góc trên-trái (`p = 0..7`), ánh xạ bảng tra 256 → **59 bin** (58 mẫu uniform có số lần chuyển bit vòng tròn `≤ 2`, bin 58 là non-uniform).
- Chuẩn hóa L1 (tổng bằng `1.0`).
- **Quy tắc xử lý khi ảnh nhỏ / mask không hợp lệ (A03):**
  - Nếu `h < 3` hoặc `w < 3`: trả vector 0 gồm 59 phần tử `float32`.
  - Nếu `mask` có kích thước không khớp `gray.shape` hoặc vùng trong `mask[1:-1, 1:-1] > 0` rỗng: fallback lấy toàn bộ pixel trong `lbp_uniform.ravel()` để bảo đảm histogram chuẩn hóa L1 hợp lệ.

### 3.3. Shape Feature (Hu Moments) — 7 chiều (A01)
- Chuyển mặt nạ về nhị phân 0/1: `binary = (bird_mask > 0).astype(np.uint8)`.
- Tính moments: `moments = cv2.moments(binary, binaryImage=True)` → `raw_hu = cv2.HuMoments(moments).flatten()`.
- Biến đổi log bảo toàn dấu (`epsilon = 1e-30`):
  - Nếu $|h_i| > 10^{-30}$: $\phi_i = -\operatorname{sign}(h_i) \cdot \log_{10}(|h_i|)$
  - Ngược lại: $\phi_i = 0.0$
- Ép kiểu `float32` gồm đúng **7 giá trị** (`hu1..hu7`). Bảng SQLite `feature_hu_moments` lưu thêm `raw_hu_json` là 7 giá trị nguyên bản trước biến đổi log.

### 3.4. Texture Features (GLCM) — 6 chiều (A02)
- Chuyển `roi_bgr` sang mức xám và lượng tử hóa về **32 mức xám** (`0..31`): `clip((gray * 32) // 256, 0, 31)`.
- Tính 12 ma trận đồng xuất hiện mức xám đối xứng (`M + M^T`) và chuẩn hóa thành phân bố xác suất $P(i, j)$ tại:
  - **3 khoảng cách:** `d ∈ {1, 2, 3}` pixel
  - **4 hướng:** `0° (0, d)`, `45° (-d, d)`, `90° (d, 0)`, `135° (d, d)`
  - Ưu tiên cặp pixel cùng nằm trong `bird_mask > 0` (fallback toàn `roi` nếu vùng mask không có cặp hợp lệ).
- Tính 6 thông số Haralick trên từng ma trận rồi lấy giá trị trung bình (không làm tròn cưỡng bức trước khi ép `float32`):
  1. `Contrast`
  2. `Dissimilarity`
  3. `Homogeneity`
  4. `ASM`
  5. `Energy` (`sqrt(ASM)` trên từng ma trận trước khi trung bình)
  6. `Correlation` (`1.0` nếu mẫu số độ lệch chuẩn `≤ 1e-12`)

---

## 4. Thứ tự ghép vector 200 chiều & Kiểm định đầu ra (A06, A08)

| Nhóm đặc trưng | Số chiều | Vị trí (1-based) | Tên cột CSV chuẩn | Bảng SQLite tương ứng |
| :--- | :---: | :---: | :--- | :--- |
| HSV | 128 | 1 – 128 | `HSV_1` .. `HSV_128` | `feature_hsv.histogram_blob` |
| LBP | 59 | 129 – 187 | `LBP_1` .. `LBP_59` | `feature_lbp.histogram_blob` |
| Hu Moments | 7 | 188 – 194 | `HU_1` .. `HU_7` | `feature_hu_moments.vector_blob` |
| GLCM | 6 | 195 – 200 | `GLCM_Contrast`, `GLCM_Dissimilarity`, `GLCM_Homogeneity`, `GLCM_ASM`, `GLCM_Energy`, `GLCM_Correlation` | `feature_glcm.vector_blob` |
| **Tổng cộng** | **200** | **1 – 200** | `image_name` + 200 cột | `BirdDatabaseManager.get_feature_matrices()` |

### Tiêu chuẩn kiểm định đối chiếu (A06, A08)
- `python scripts/verify_db.py --features-csv <path/to/features.csv> --gallery-manifest <path/to/gallery_manifest.csv> --excluded-duplicates <path/to/excluded_duplicates.csv>`
- Yêu cầu đạt: 1.000/1.000 ảnh khớp tên, đúng đủ 200 cột theo đúng thứ tự, `0` giá trị `NaN/Inf`, tổng L1 histogram `HSV` và `LBP` xấp xỉ `1.0`, và `max_abs_diff == 0.0` (hoặc `<= 1e-6`) giữa Pipeline, CSV (`MinhNVT61/BirdFeatureExtraction`) và SQLite (`data/bird_database.db`).
