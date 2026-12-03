"""Đọc và ánh xạ metadata từ bộ ảnh chim đậu Filtered_Perched_Birds (và hỗ trợ CUB-200-2011).

Nguồn ưu tiên:
- File CSV `Filtered_Perched_Birds_metadata.csv` của bộ `Filtered_Perched_Birds_Final_1000`, khớp 1-1
  với toàn bộ ảnh trong thư mục `Filtered_Perched_Birds/` (1000 ảnh 320x240, 178 loài).
- Nếu không có file CSV, tự động đọc danh sách ảnh `*.jpg` trong thư mục và tách tên loài
  từ tên tệp dạng `bird_0001_Red_winged_Blackbird.jpg`.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class CUBBirdMetadata:
    processed_index: int                                 # 1..N
    file_name: str                                       # Vd: bird_0001_Red_winged_Blackbird.jpg
    image_path: str                                      # Đường dẫn tương đối: Filtered_Perched_Birds/...
    disk_path: Path                                      # Đường dẫn thực tế trên đĩa để đọc file ảnh
    cub_image_id: Optional[int]
    cub_class_id: Optional[int]
    species_code: Optional[str]                          # Vd: 010.Red_winged_Blackbird
    species_name: str                                    # Vd: Red winged Blackbird
    original_rel_path: Optional[str] = None              # Vd: 010.Red_winged_Blackbird/...jpg
    source_dataset: Optional[str] = None
    source_url: Optional[str] = None
    license_status: Optional[str] = None
    provenance_verified: bool = False
    duplicate_group_id: Optional[str] = None
    bbox: Optional[Tuple[float, float, float, float]] = None
    parts: Dict[int, Tuple[float, float]] = field(default_factory=dict)


def format_species_name(species_code: str) -> Tuple[Optional[int], str]:
    """Tách mã lớp CUB và tên loài chuẩn từ chuỗi dạng '010.Red_winged_Blackbird'."""
    if "." in species_code:
        prefix, raw_name = species_code.split(".", 1)
        cub_class_id = int(prefix) if prefix.isdigit() else None
    else:
        cub_class_id = None
        raw_name = species_code
    clean_name = raw_name.replace("_", " ").strip()
    return cub_class_id, clean_name


def _species_name_from_filename(file_name: str) -> str:
    """Trích tên loài từ tên tệp dạng 'bird_0001_Red_winged_Blackbird.jpg'."""
    stem = Path(file_name).stem
    match = re.match(r"^bird_\d+_(.+)$", stem)
    raw = match.group(1) if match else stem
    return raw.replace("_", " ").strip()


def _load_gallery_manifest_map(gallery_manifest: Optional[Path]) -> Dict[str, Dict[str, str]]:
    """Đọc bảng tra thông tin nguồn gốc, quyền sử dụng và duplicate_group_id từ gallery_manifest.csv."""
    if gallery_manifest is None or not gallery_manifest.exists():
        return {}
    mapping: Dict[str, Dict[str, str]] = {}
    with gallery_manifest.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            fn = (row.get("file_name") or row.get("filename") or "").strip()
            if fn:
                mapping[fn] = row
    return mapping


def load_filtered_birds_metadata(
    processed_dir: Path,
    metadata_csv: Optional[Path] = None,
    max_images: Optional[int] = None,
    gallery_manifest: Optional[Path] = None,
) -> List[CUBBirdMetadata]:
    """Đọc toàn bộ metadata của bộ ảnh Filtered_Perched_Birds từ file CSV (hoặc quét thư mục)."""
    if not processed_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh: {processed_dir}")

    if gallery_manifest is None:
        candidate_manifest = processed_dir.parent / "gallery_manifest.csv"
        if candidate_manifest.exists():
            gallery_manifest = candidate_manifest
    manifest_map = _load_gallery_manifest_map(gallery_manifest)

    results: List[CUBBirdMetadata] = []

    if metadata_csv is not None and metadata_csv.exists():
        with metadata_csv.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                if max_images is not None and max_images > 0 and len(results) >= max_images:
                    break

                file_name = row["filename"].strip()
                disk_path = (processed_dir / file_name).resolve()
                if not disk_path.exists():
                    raise FileNotFoundError(f"Thiếu file ảnh theo metadata CSV: {disk_path}")

                species_code = row.get("species_name", "").strip() or None
                if species_code:
                    parsed_cid, clean_name = format_species_name(species_code)
                else:
                    parsed_cid = None
                    clean_name = _species_name_from_filename(file_name)

                raw_sid = row.get("species_id", "").strip()
                cub_class_id = int(raw_sid) if raw_sid.isdigit() else parsed_cid

                raw_iid = row.get("image_id", "").strip()
                cub_image_id = int(raw_iid) if raw_iid.isdigit() else None

                orig_rel = row.get("orig_rel_path", "").strip() or None

                m_row = manifest_map.get(file_name)
                if m_row is not None:
                    source_dataset = m_row.get("source_dataset", "").strip() or None
                    source_url = m_row.get("source_url", "").strip() or None
                    license_status = m_row.get("license", "").strip() or None
                    provenance_verified = bool(source_dataset and source_url and license_status)
                    dup_group = m_row.get("duplicate_group_id", "").strip() or None
                else:
                    # KHÔNG tự điền mặc định CUB/Caltech nếu ảnh không có trong gallery_manifest.csv
                    source_dataset = None
                    source_url = None
                    license_status = None
                    provenance_verified = False
                    dup_group = None

                results.append(
                    CUBBirdMetadata(
                        processed_index=idx,
                        file_name=file_name,
                        image_path=f"{processed_dir.name}/{file_name}",
                        disk_path=disk_path,
                        cub_image_id=cub_image_id,
                        cub_class_id=cub_class_id,
                        species_code=species_code,
                        species_name=clean_name,
                        original_rel_path=orig_rel,
                        source_dataset=source_dataset,
                        source_url=source_url,
                        license_status=license_status,
                        provenance_verified=provenance_verified,
                        duplicate_group_id=dup_group,
                    )
                )
        return results

    # Fallback: quét trực tiếp tất cả ảnh *.jpg trong thư mục nếu không có CSV
    img_files = sorted(processed_dir.glob("*.jpg"))
    for idx, img_path in enumerate(img_files, start=1):
        if max_images is not None and max_images > 0 and len(results) >= max_images:
            break
        clean_name = _species_name_from_filename(img_path.name)
        m_row = manifest_map.get(img_path.name)
        if m_row is not None:
            source_dataset = m_row.get("source_dataset", "").strip() or None
            source_url = m_row.get("source_url", "").strip() or None
            license_status = m_row.get("license", "").strip() or None
            provenance_verified = bool(source_dataset and source_url and license_status)
            dup_group = m_row.get("duplicate_group_id", "").strip() or None
        else:
            source_dataset = None
            source_url = None
            license_status = None
            provenance_verified = False
            dup_group = None
        results.append(
            CUBBirdMetadata(
                processed_index=idx,
                file_name=img_path.name,
                image_path=f"{processed_dir.name}/{img_path.name}",
                disk_path=img_path.resolve(),
                cub_image_id=None,
                cub_class_id=None,
                species_code=None,
                species_name=clean_name,
                source_dataset=source_dataset,
                source_url=source_url,
                license_status=license_status,
                provenance_verified=provenance_verified,
                duplicate_group_id=dup_group,
            )
        )
    return results


def load_processed_birds_metadata(
    processed_dir: Path,
    cub_dir: Optional[Path] = None,
    max_images: Optional[int] = None,
    metadata_csv: Optional[Path] = None,
    gallery_manifest: Optional[Path] = None,
) -> List[CUBBirdMetadata]:
    """Hàm tương thích ngược: ưu tiên đọc từ CSV Filtered_Perched_Birds, fallback CUB_200_2011."""
    if metadata_csv is not None and metadata_csv.exists():
        return load_filtered_birds_metadata(
            processed_dir=processed_dir,
            metadata_csv=metadata_csv,
            max_images=max_images,
            gallery_manifest=gallery_manifest,
        )

    # Kiểm tra nếu có file <folder>_metadata.csv nằm cạnh thư mục ảnh
    sibling_csv = processed_dir.parent / f"{processed_dir.name}_metadata.csv"
    if sibling_csv.exists():
        return load_filtered_birds_metadata(
            processed_dir=processed_dir,
            metadata_csv=sibling_csv,
            max_images=max_images,
            gallery_manifest=gallery_manifest,
        )

    # Nếu không có CSV và có bộ Processed_Birds cũ + CUB_200_2011
    if cub_dir is not None and (processed_dir / "bird_1.jpg").exists():
        images_txt = cub_dir / "images.txt"
        bboxes_txt = cub_dir / "bounding_boxes.txt"
        parts_txt = cub_dir / "parts" / "part_locs.txt"
        if images_txt.exists() and bboxes_txt.exists() and parts_txt.exists():
            image_entries: List[Tuple[int, str]] = []
            with images_txt.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        image_entries.append((int(parts[0]), parts[1]))

            bbox_dict: Dict[int, Tuple[float, float, float, float]] = {}
            with bboxes_txt.open("r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        bbox_dict[int(parts[0])] = (
                            float(parts[1]),
                            float(parts[2]),
                            float(parts[3]),
                            float(parts[4]),
                        )

            parts_by_img: Dict[int, Dict[int, Tuple[float, float]]] = {}
            with parts_txt.open("r", encoding="utf-8") as f:
                for line in f:
                    tokens = line.strip().split()
                    if len(tokens) == 5 and tokens[4] == "1":
                        parts_by_img.setdefault(int(tokens[0]), {})[int(tokens[1])] = (
                            float(tokens[2]),
                            float(tokens[3]),
                        )

            limit = max_images if (max_images is not None and max_images > 0) else 1000
            results: List[CUBBirdMetadata] = []
            count = 0
            for cub_img_id, rel_path in image_entries:
                if count >= limit:
                    break
                img_parts = parts_by_img.get(cub_img_id, {})
                if 2 not in img_parts or 14 not in img_parts:
                    continue
                if not (cub_dir / "images" / rel_path).exists():
                    continue
                bbox = bbox_dict.get(cub_img_id)
                if bbox is None or int(bbox[2]) <= 0 or int(bbox[3]) <= 0:
                    continue
                count += 1
                file_name = f"bird_{count}.jpg"
                processed_path = processed_dir / file_name
                if not processed_path.exists():
                    raise FileNotFoundError(f"Thiếu file ảnh đã xử lý: {processed_path}")
                species_code = rel_path.split("/")[0]
                cub_class_id, species_name = format_species_name(species_code)
                results.append(
                    CUBBirdMetadata(
                        processed_index=count,
                        file_name=file_name,
                        image_path=f"{processed_dir.name}/{file_name}",
                        disk_path=processed_path.resolve(),
                        cub_image_id=cub_img_id,
                        cub_class_id=cub_class_id,
                        species_code=species_code,
                        species_name=species_name,
                        original_rel_path=rel_path,
                        bbox=bbox,
                        parts=img_parts,
                    )
                )
            return results

    return load_filtered_birds_metadata(
        processed_dir=processed_dir,
        metadata_csv=None,
        max_images=max_images,
    )
