"""Đọc và ánh xạ metadata từ CUB-200-2011 sang 1000 ảnh trong Processed_Birds.

Quy tắc ánh xạ tái lập chính xác logic của xuly.py / demloaichim.py:
- Duyệt theo thứ tự file CUB_200_2011/images.txt.
- Lọc các ảnh thấy rõ cả Mỏ (part_id = 2) và Đuôi (part_id = 14).
- Lấy tối đa 1000 ảnh hợp lệ, tương ứng bird_1.jpg .. bird_1000.jpg.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class CUBBirdMetadata:
    processed_index: int                          # 1..1000 (tương ứng bird_1.jpg..bird_1000.jpg)
    file_name: str                                # bird_1.jpg
    image_path: str                               # Đường dẫn tương đối lưu vào CSDL: Processed_Birds/bird_1.jpg
    disk_path: Path                               # Đường dẫn thực tế trên đĩa để đọc file ảnh khi trích xuất
    cub_image_id: int
    cub_class_id: int
    species_code: str                             # Vd: 001.Black_footed_Albatross
    species_name: str                             # Vd: Black footed Albatross
    original_rel_path: str                        # Vd: 001.Black_footed_Albatross/...jpg
    bbox: Tuple[float, float, float, float]       # (x, y, width, height) trên ảnh gốc
    parts: Dict[int, Tuple[float, float]]         # Các điểm mốc sinh học visible=1 (part_id -> (x, y))


def format_species_name(species_code: str) -> Tuple[Optional[int], str]:
    """Tách mã lớp CUB và tên loài chuẩn từ chuỗi dạng '001.Black_footed_Albatross'."""
    if "." in species_code:
        prefix, raw_name = species_code.split(".", 1)
        cub_class_id = int(prefix) if prefix.isdigit() else None
    else:
        cub_class_id = None
        raw_name = species_code
    clean_name = raw_name.replace("_", " ").strip()
    return cub_class_id, clean_name


def load_processed_birds_metadata(
    processed_dir: Path,
    cub_dir: Path,
    max_images: int = 1000,
) -> List[CUBBirdMetadata]:
    """Đọc toàn bộ metadata CUB-200-2011 khớp với các file bird_1.jpg..bird_N.jpg."""
    images_txt = cub_dir / "images.txt"
    bboxes_txt = cub_dir / "bounding_boxes.txt"
    parts_txt = cub_dir / "parts" / "part_locs.txt"

    if not images_txt.exists() or not bboxes_txt.exists() or not parts_txt.exists():
        raise FileNotFoundError(
            f"Không tìm thấy đầy đủ file metadata trong thư mục CUB_200_2011: {cub_dir}"
        )

    # 1. Đọc danh sách ảnh gốc theo đúng thứ tự
    image_entries: List[Tuple[int, str]] = []
    with images_txt.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                image_entries.append((int(parts[0]), parts[1]))

    # 2. Đọc bounding boxes
    bbox_dict: Dict[int, Tuple[float, float, float, float]] = {}
    with bboxes_txt.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                img_id = int(parts[0])
                bbox_dict[img_id] = (
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )

    # 3. Đọc tọa độ các bộ phận visible=1
    parts_by_img: Dict[int, Dict[int, Tuple[float, float]]] = {}
    with parts_txt.open("r", encoding="utf-8") as f:
        for line in f:
            tokens = line.strip().split()
            if len(tokens) == 5 and tokens[4] == "1":
                img_id = int(tokens[0])
                part_id = int(tokens[1])
                parts_by_img.setdefault(img_id, {})[part_id] = (
                    float(tokens[2]),
                    float(tokens[3]),
                )

    # 4. Ánh xạ 1-1 với bird_1.jpg .. bird_1000.jpg
    results: List[CUBBirdMetadata] = []
    count = 0
    for cub_img_id, rel_path in image_entries:
        if count >= max_images:
            break

        img_parts = parts_by_img.get(cub_img_id, {})
        # Điều kiện lọc giống hệt xuly.py: thấy rõ cả Mỏ (2) và Đuôi (14)
        if 2 not in img_parts or 14 not in img_parts:
            continue

        orig_img_file = cub_dir / "images" / rel_path
        if not orig_img_file.exists():
            continue

        bbox = bbox_dict.get(cub_img_id)
        if bbox is None or int(bbox[2]) <= 0 or int(bbox[3]) <= 0:
            continue

        count += 1
        file_name = f"bird_{count}.jpg"
        processed_path = processed_dir / file_name
        if not processed_path.exists():
            raise FileNotFoundError(
                f"Thiếu file ảnh đã xử lý: {processed_path} (cub_image_id={cub_img_id})"
            )

        species_code = rel_path.split("/")[0]
        cub_class_id, species_name = format_species_name(species_code)

        results.append(
            CUBBirdMetadata(
                processed_index=count,
                file_name=file_name,
                image_path=f"{processed_dir.name}/{file_name}",
                disk_path=processed_path.resolve(),
                cub_image_id=cub_img_id,
                cub_class_id=cub_class_id if cub_class_id is not None else 0,
                species_code=species_code,
                species_name=species_name,
                original_rel_path=rel_path,
                bbox=bbox,
                parts=img_parts,
            )
        )

    return results
