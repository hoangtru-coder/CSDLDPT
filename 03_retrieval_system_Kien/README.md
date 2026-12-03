# Bird_CBIR — Phần 4

Phần của Trần Trung Kiên (B23DCCN470) gồm truy vấn ảnh tương đồng, tính khoảng cách, kết hợp đặc trưng, xếp hạng Top 5, giao diện Streamlit và đánh giá kết quả. Gói kèm mã kết nối đầu vào và dữ liệu giả lập để kiểm thử.

## Chạy demo MOCK trên Windows

Mở PowerShell tại thư mục vừa giải nén và dùng Python 3.13.

```powershell
py -3.13 -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install '.[real,ui,dev]'
& $py -m streamlit run src/bird_cbir/app.py
```

Chọn **MOCK**, chọn ảnh mẫu và bấm **Tìm kiếm Top 5**.

```powershell
& $py -m pytest tests
```

Chế độ REAL và các script thực nghiệm A01–A08 cần ghép với bộ bàn giao của nhóm, gồm bộ trích xuất của Minh, SQLite của Trụ, tệp cấu hình tương ứng và bộ ảnh. Các đầu vào này được cung cấp riêng.
