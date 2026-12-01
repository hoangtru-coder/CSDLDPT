"""Cấu hình trung tâm cho hệ CSDL lưu trữ ảnh chim và 4 đặc trưng đa phương tiện."""

from pathlib import Path

# Thư mục gốc của dự án
PROJECT_ROOT = Path(__file__).resolve().parent

# Đường dẫn bộ dữ liệu ảnh chim đậu Filtered_Perched_Birds_Final_1000 (1000 ảnh 320x240, 178 loài)
DEFAULT_DATASET_ROOT = Path(r"C:\Users\hoang\Downloads\Filtered_Perched_Birds_Final_1000")
DEFAULT_PROCESSED_DIR = DEFAULT_DATASET_ROOT / "Filtered_Perched_Birds"
DEFAULT_METADATA_CSV = DEFAULT_DATASET_ROOT / "Filtered_Perched_Birds_metadata.csv"
DEFAULT_GALLERY_MANIFEST = DEFAULT_DATASET_ROOT / "gallery_manifest.csv"
DEFAULT_CUB_DIR = Path(r"C:\BaiTap_CSDLDPT\CUB_200_2011")

# Thông tin nguồn dữ liệu & trạng thái quyền sử dụng mặc định (Caltech CUB-200-2011)
DEFAULT_SOURCE_DATASET = "CUB-200-2011"
DEFAULT_SOURCE_URL = "https://data.caltech.edu/records/65de6-vp158"
DEFAULT_LICENSE_STATUS = "Noncommercial research/education; individual image rights retained"

# Kích thước ảnh chuẩn mặc định của bộ dữ liệu Filtered_Perched_Birds
DEFAULT_IMAGE_WIDTH = 320
DEFAULT_IMAGE_HEIGHT = 240

# Đường dẫn file SQL schema và file CSDL SQLite đầu ra
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "bird_database.db"

# Tham số trích xuất 4 đặc trưng theo báo cáo
HSV_BINS = (8, 4, 4)                  # 8 x 4 x 4 = 128 bins
LBP_NEIGHBORS_P = 8                   # P = 8 pixel lân cận
LBP_RADIUS_R = 1.0                    # R = 1 bán kính vùng lân cận
LBP_METHOD = "uniform"                # 59 bins (58 mẫu uniform + 1 mẫu non-uniform)
LBP_VECTOR_DIM = 59
HU_VECTOR_DIM = 7                     # 7 bất biến Hu Moments (phi_1 .. phi_7)
GLCM_LEVELS = 32                      # Lượng tử hóa về 32 mức xám
GLCM_DISTANCES = (1, 2, 3)            # Khoảng cách 1, 2 và 3 pixel
GLCM_ANGLES_DEG = (0, 45, 90, 135)    # 4 hướng: 0°, 45°, 90°, 135°
GLCM_VECTOR_DIM = 6                   # [contrast, dissimilarity, homogeneity, asm, energy, correlation]
