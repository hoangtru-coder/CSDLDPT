# Nghiệm thu đầu vào Phần 4

**INTEGRATION PASS** cho cặp upstream và bộ artifact trong integration/UPSTREAM_LOCK.json.

| Mã | Trạng thái | Bằng chứng |
|---|---|---|
| A01 | PASS | Hu 7D float32, mask 0/1 và signed log theo FeatureSpec. Hai extractor và DB khớp trên 1.000 ảnh. Ca mask rỗng đã kiểm bằng test_contract.py. |
| A02 | PASS | GLCM 6D, fallback toàn ROI theo offset. Sai lệch lớn nhất 0 trên bộ hiện tại, ca mask rỗng đã kiểm. Báo cáo cũ ghi 3,8147e-6. Thử lại với snapshot mới và CSV gốc của Minh cho sai số 0, kể cả khi tái xuất CSV không làm tròn. Chưa quy kết nguyên nhân chi tiết cho snapshot lịch sử. |
| A03 | PASS | LBP 59D chuẩn hóa L1. Ca mask rỗng/sai kích thước và ảnh nhỏ đã kiểm. |
| A04 | PASS | ROI và mask khớp trên 30 ảnh thuộc 30 loài. Ảnh trung gian trong audit/A04, tỷ lệ foreground trong PARITY.json. Kiểm tra sự đồng nhất, chưa đo độ chính xác phân đoạn. |
| A05 | PASS | FeatureSpec JSON khóa hợp đồng tích hợp, FeatureSpec Markdown là đặc tả nguồn. |
| A06 | PASS | 1.000 × 200 phần tử khớp từng bit giữa Minh, Trụ, CSV tái xuất và SQLite. Kiểm định SQLite độc lập đạt, gồm manifest và danh sách loại trùng. |
| A07 | PASS | Hai full SHA, nguồn, branch, runtime và hash artifact trong UPSTREAM_LOCK.json. |
| A08 | PASS | Đúng thứ tự 201 cột gồm tên ảnh, 0 NaN/Inf, đúng số chiều từng nhóm và L1 cho HSV/LBP. Mapping ID/tên/đường dẫn/loài của 1.000 ảnh khớp snapshot REAL trước. |

SQLite SHA-256: 33346c12689e464dcc38664ab30837274bcd5a8f016bf37e9b6d53c61eb9149d

CSV SHA-256: 82895c4d371369800155b292cb6a84b1b6592541c4e1fa0c4a6a6d955404f2bc

Kiểm thử: 10/10 bộ test CSDL của Trụ và 2/2 test tích hợp. Test CSDL được chạy lại với quyền thư mục tạm và vị trí ảnh local được truyền ở runtime. Hai repository nguồn giữ nguyên.
