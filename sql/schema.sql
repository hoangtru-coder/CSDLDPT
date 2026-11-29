-- ============================================================================
-- HỆ CƠ SỞ DỮ LIỆU ĐA PHƯƠNG TIỆN - ĐỀ TÀI: LƯU TRỮ VÀ TÌM KIẾM ẢNH CHIM
-- Hệ quản trị CSDL: SQLite 3 (tương thích chuẩn SQL)
-- Mô tả: Lưu trữ thông tin loài chim, metadata ảnh, đường dẫn ảnh và 4 nhóm
--        đặc trưng: HSV Color Histogram, LBP Texture, Hu Moments, Beak/Head Ratio.
-- ============================================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------------------
-- 1. BẢNG SPECIES: Lưu danh mục các loài chim
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS species (
    species_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    cub_class_id  INTEGER UNIQUE,
    species_code  TEXT UNIQUE,
    species_name  TEXT NOT NULL,
    description   TEXT,
    created_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

-- ----------------------------------------------------------------------------
-- 2. BẢNG IMAGES: Lưu thông tin ảnh, khóa ngoại tới loài chim và đường dẫn ảnh
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS images (
    image_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    cub_image_id      INTEGER UNIQUE,
    species_id        INTEGER NOT NULL,
    file_name         TEXT NOT NULL,
    image_path        TEXT NOT NULL UNIQUE,
    original_rel_path TEXT,
    width             INTEGER NOT NULL DEFAULT 256 CHECK (width > 0),
    height            INTEGER NOT NULL DEFAULT 256 CHECK (height > 0),
    file_format       TEXT NOT NULL DEFAULT 'jpg',
    file_size_bytes   INTEGER CHECK (file_size_bytes >= 0),
    orientation       TEXT NOT NULL DEFAULT 'right'
                      CHECK (orientation IN ('right', 'left', 'unknown')),
    created_at        TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (species_id)
        REFERENCES species(species_id)
        ON DELETE RESTRICT
        ON UPDATE CASCADE
);

-- ----------------------------------------------------------------------------
-- 3. BẢNG FEATURE_HSV: Lưu đặc trưng màu sắc Color Histogram (không gian HSV)
--    - histogram_blob: lưu mảng float32 nhị phân (tối ưu tốc độ truy vấn/tính toán)
--    - histogram_json: lưu dạng JSON (dễ đọc, kiểm tra trực quan)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_hsv (
    image_id        INTEGER PRIMARY KEY,
    h_bins          INTEGER NOT NULL DEFAULT 8 CHECK (h_bins > 0),
    s_bins          INTEGER NOT NULL DEFAULT 4 CHECK (s_bins > 0),
    v_bins          INTEGER NOT NULL DEFAULT 4 CHECK (v_bins > 0),
    vector_dim      INTEGER NOT NULL CHECK (vector_dim > 0),
    histogram_blob  BLOB NOT NULL,
    histogram_json  TEXT NOT NULL,
    dominant_hue    REAL NOT NULL,
    mean_h          REAL NOT NULL,
    mean_s          REAL NOT NULL,
    mean_v          REAL NOT NULL,
    is_normalized   INTEGER NOT NULL DEFAULT 1 CHECK (is_normalized IN (0, 1)),
    extracted_at    TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (image_id)
        REFERENCES images(image_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

-- ----------------------------------------------------------------------------
-- 4. BẢNG FEATURE_LBP: Lưu đặc trưng kết cấu Texture (Local Binary Patterns)
--    - Công thức: LBP_{P,R} = sum_{p=0}^{P-1} s(g_p - g_c) * 2^p
--    - Mặc định: P = 8, R = 1, method = 'uniform' (59 bins)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_lbp (
    image_id         INTEGER PRIMARY KEY,
    neighbors_p      INTEGER NOT NULL DEFAULT 8 CHECK (neighbors_p > 0),
    radius_r         REAL NOT NULL DEFAULT 1.0 CHECK (radius_r > 0),
    method           TEXT NOT NULL DEFAULT 'uniform',
    vector_dim       INTEGER NOT NULL CHECK (vector_dim > 0),
    histogram_blob   BLOB NOT NULL,
    histogram_json   TEXT NOT NULL,
    texture_entropy  REAL NOT NULL,
    texture_energy   REAL NOT NULL,
    extracted_at     TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (image_id)
        REFERENCES images(image_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

-- ----------------------------------------------------------------------------
-- 5. BẢNG FEATURE_HU_MOMENTS: Lưu đặc trưng hình dạng tổng thể (7 Hu Moments)
--    - hu1..hu7: 7 giá trị sau biến đổi log bảo toàn dấu -sign(h)*log10(|h|)
--    - raw_hu_json: 7 giá trị Hu Moments nguyên bản trước biến đổi log
--    - vector_blob: mảng float32 gồm 7 phần tử [hu1..hu7]
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_hu_moments (
    image_id      INTEGER PRIMARY KEY,
    hu1           REAL NOT NULL,
    hu2           REAL NOT NULL,
    hu3           REAL NOT NULL,
    hu4           REAL NOT NULL,
    hu5           REAL NOT NULL,
    hu6           REAL NOT NULL,
    hu7           REAL NOT NULL,
    raw_hu_json   TEXT NOT NULL,
    vector_blob   BLOB NOT NULL,
    contour_area  REAL NOT NULL CHECK (contour_area >= 0),
    aspect_ratio  REAL NOT NULL CHECK (aspect_ratio > 0),
    extracted_at  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (image_id)
        REFERENCES images(image_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

-- ----------------------------------------------------------------------------
-- 6. BẢNG FEATURE_MORPHOLOGY: Lưu đặc trưng hình thái (Beak/Head Ratio)
--    - Công thức chính: R1 = L_beak / L_head
--    - Các tỷ lệ bổ trợ: tail_body_ratio, body_aspect_ratio
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_morphology (
    image_id           INTEGER PRIMARY KEY,
    beak_length        REAL NOT NULL CHECK (beak_length >= 0),
    head_length        REAL NOT NULL CHECK (head_length > 0),
    beak_head_ratio    REAL NOT NULL CHECK (beak_head_ratio >= 0),
    tail_body_ratio    REAL,
    body_aspect_ratio  REAL,
    estimation_method  TEXT NOT NULL DEFAULT 'cub_keypoints'
                       CHECK (estimation_method IN ('cub_keypoints', 'contour_heuristic', 'manual')),
    extracted_at       TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (image_id)
        REFERENCES images(image_id)
        ON DELETE CASCADE
        ON UPDATE CASCADE
);

-- ----------------------------------------------------------------------------
-- 7. CHỈ MỤC (INDEX) TỐI ƯU TỐC ĐỘ TRUY XUẤT
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_species_name
    ON species(species_name);

CREATE INDEX IF NOT EXISTS idx_images_species_id
    ON images(species_id);

CREATE INDEX IF NOT EXISTS idx_images_file_name
    ON images(file_name);

CREATE INDEX IF NOT EXISTS idx_hsv_dominant_hue
    ON feature_hsv(dominant_hue);

CREATE INDEX IF NOT EXISTS idx_lbp_entropy
    ON feature_lbp(texture_entropy);

CREATE INDEX IF NOT EXISTS idx_morphology_beak_head_ratio
    ON feature_morphology(beak_head_ratio);

-- ----------------------------------------------------------------------------
-- 8. VIEW TỔNG HỢP: Truy xuất nhanh thông tin ảnh + loài + tóm tắt 4 đặc trưng
-- ----------------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS v_bird_features_summary AS
SELECT
    i.image_id,
    i.cub_image_id,
    i.file_name,
    i.image_path,
    s.species_id,
    s.species_code,
    s.species_name,
    i.width,
    i.height,
    i.orientation,
    hsv.vector_dim       AS hsv_dim,
    hsv.dominant_hue,
    hsv.mean_h,
    hsv.mean_s,
    hsv.mean_v,
    lbp.vector_dim       AS lbp_dim,
    lbp.texture_entropy,
    lbp.texture_energy,
    hu.hu1,
    hu.hu2,
    hu.hu3,
    hu.hu4,
    hu.hu5,
    hu.hu6,
    hu.hu7,
    hu.contour_area,
    hu.aspect_ratio      AS shape_aspect_ratio,
    m.beak_length,
    m.head_length,
    m.beak_head_ratio,
    m.tail_body_ratio,
    m.body_aspect_ratio,
    m.estimation_method
FROM images i
JOIN species s            ON i.species_id = s.species_id
LEFT JOIN feature_hsv hsv ON i.image_id = hsv.image_id
LEFT JOIN feature_lbp lbp ON i.image_id = lbp.image_id
LEFT JOIN feature_hu_moments hu ON i.image_id = hu.image_id
LEFT JOIN feature_morphology m  ON i.image_id = m.image_id;
