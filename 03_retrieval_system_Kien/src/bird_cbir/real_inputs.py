"""Preflight the enrolled REAL dataset without executing the search engine."""
import csv
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .adapters.sqlite_gallery import FEATURES, SQLiteGallery, sha256_file
from .evaluation import check_splits
from .models import Problem
from .query import MAX_UPLOAD_BYTES, PillowImageDecoder


SAME = "same_species_proxy"
VISUAL = "visual_outside_species"


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def index_unique(rows, field):
    index = {}
    for row in rows:
        key = row[field]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"Thiếu hoặc trùng {field}.")
        index[key] = row
    return index


def media_path(root: Path, location: str) -> Path:
    relative = Path(location)
    path = (root / relative).resolve()
    if relative.is_absolute() or ":" in location or not path.is_relative_to(root) or path == root:
        raise ValueError("Đường dẫn ảnh phải nằm trong media root.")
    return path


def _check_image(root, entry, decoder):
    try:
        path = media_path(root, entry["image_path"])
        if path.stat().st_size > MAX_UPLOAD_BYTES:
            return "UPLOAD_TOO_LARGE"
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != entry["processed_sha256"]:
            return "MEDIA_HASH_MISMATCH"
        decoded = decoder.decode(payload)
        if isinstance(decoded, Problem):
            return decoded.code
        expected = (int(entry["processed_width"]), int(entry["processed_height"]))
        if decoded.original_format != "JPEG" or (decoded.width, decoded.height) != expected:
            return "MEDIA_FORMAT_OR_SIZE_MISMATCH"
    except OSError:
        return "MEDIA_UNAVAILABLE"
    except (RuntimeError, ValueError):
        return "MEDIA_PATH_OR_METADATA_INVALID"
    return None


def inspect_inputs(handoff, media, sqlite_path, read_json, *, judgments_path=None, judgments_sha256=None):
    """Use the prior handoff lock and validate both cohorts against canonical manifests."""
    media = media.resolve(strict=True)
    lock = read_json(handoff / "experiment.template.json")
    if (
        (lock["mode"], lock["dataset"], lock["k"], lock["profiles"])
        != ("REAL", "REAL", 5, ["B0_V2", "FUSION4_GLCM_V2"])
    ):
        raise ValueError("Lock không khớp giao thức REAL.")
    if (judgments_path is None) != (judgments_sha256 is None):
        raise ValueError("Cần cả đường dẫn và SHA-256 khi dùng nhãn đã duyệt.")
    judgments_path = judgments_path or handoff / "relevance.json"
    locked_paths = {
        "gallery_manifest": (media / "gallery_manifest.csv", lock["gallery_manifest_sha256"]),
        "query_manifest": (media / "query_manifest.csv", lock["test_manifest_sha256"]),
        "duplicate_manifest": (media / "duplicate_manifest.csv", lock["duplicate_manifest_sha256"]),
        "queries": (handoff / "queries.json", lock["queries_sha256"]),
        "judgments": (judgments_path, lock["initial_judgments_sha256"] if judgments_sha256 is None else judgments_sha256),
    }
    for key, (path, expected) in locked_paths.items():
        if sha256_file(path) != expected:
            raise ValueError(f"SHA-256 không khớp: {key}.")
    gallery = index_unique(csv_rows(locked_paths["gallery_manifest"][0]), "image_id")
    query_manifest = index_unique(csv_rows(locked_paths["query_manifest"][0]), "image_id")
    gallery_ids = index_unique(csv_rows(handoff / "gallery_ids.csv"), "image_id")
    query_list = index_unique(csv_rows(handoff / "danh_sach_75_query.csv"), "query_id")
    enrollment = read_json(locked_paths["queries"][0])
    relevance = read_json(judgments_path)
    if enrollment["dataset"] != "REAL" or relevance["dataset"] != "REAL":
        raise ValueError("Chỉ nhận dữ liệu có provenance REAL.")
    enrolled = index_unique(enrollment["queries"], "id")
    judgments = relevance["judgments"]
    if set(gallery) != set(gallery_ids) or not (set(query_manifest) == set(enrolled) == set(judgments) == set(query_list)):
        raise ValueError("Tập ID không khớp giữa các manifest và bộ đánh giá.")

    species = Counter(row["species_id"] for row in gallery.values())
    if (len(gallery), len(species), len(enrolled)) != (1000, 178, 75):
        raise ValueError("Sai số lượng gallery, loài hoặc query đã khóa.")
    for group in (gallery, query_manifest):
        for entry in group.values():
            if (entry["processed_width"], entry["processed_height"]) != ("320", "240"):
                raise ValueError("Kích thước trong manifest khác 320×240.")
    combined = list(gallery.values()) + list(query_manifest.values())
    for field in ("original_image_id", "original_sha256", "processed_sha256", "processed_pixel_sha256", "file_name"):
        index_unique(combined, field)
    split = check_splits(
        {"image_id": f"{name}:{ident}", "split": name, "sha256": row["processed_sha256"],
         "duplicate_group": row["duplicate_group_id"] or None}
        for name, entries in (("gallery", gallery), ("test", query_manifest)) for ident, row in entries.items()
    )
    members = index_unique(combined, "candidate_key")
    membership = index_unique(csv_rows(locked_paths["duplicate_manifest"][0]), "candidate_key")
    known = Counter()
    gallery_keys = {r["candidate_key"] for r in gallery.values()}
    for key, row in membership.items():
        selected = members.get(key)
        flags = (str(key in gallery_keys), str(selected is not None and key not in gallery_keys))
        if (row["included_gallery"], row["included_query"]) != flags:
            raise ValueError(f"Cờ chọn trong duplicate manifest sai cho {key}.")
        if selected is not None:
            if selected["duplicate_group_id"] != row["duplicate_group_id"] or not row["duplicate_group_id"]:
                raise ValueError(f"Nhóm gần trùng không khớp cho {key}.")
            known[row["duplicate_group_id"]] += 1
    if any(count > 1 for count in known.values()) or sum(known.values()) != sum(
        bool(row["duplicate_group_id"]) for row in combined
    ):
        raise ValueError("Tập ảnh có nhóm gần trùng chọn lặp hoặc thiếu liên kết manifest.")

    by_species = {}
    for ident, row in gallery.items():
        id_row = gallery_ids[ident]
        for left, right in (("manifest_image_id", "image_id"), ("file_name", "file_name"),
                            ("path", "image_path"), ("cub_image_id", "original_image_id"),
                            ("sha256", "processed_sha256")):
            if id_row[left] != row[right]:
                raise ValueError(f"Ánh xạ gallery sai tại image_id={ident}.")
        by_species.setdefault(row["species_id"], set()).add(ident)

    cohorts, visual_coverage = Counter(), {}
    positives = set()
    for ident, query in enrolled.items():
        row = query_manifest[ident]
        related = by_species.get(row["species_id"], set())
        cohort = SAME if related else VISUAL
        cohorts[cohort] += 1
        if (query["file"], query["sha256"], query["duplicate_group"], query["cohort"]) != (
            row["image_path"], row["processed_sha256"], row["duplicate_group_id"] or None, cohort
        ):
            raise ValueError(f"Enrollment không khớp query manifest, query_id={ident}.")
        public = query_list[ident]
        if (public["cub_image_id"], public["cub_species_id"], public["species_name"], public["species_in_gallery"],
                public["same_species_gallery_count"], public["cohort"], public["image_path"],
                public["image_sha256"], public["duplicate_group_id"]) != (
                row["original_image_id"], row["species_id"], row["species_name"], "yes" if related else "no",
                str(len(related)), cohort, row["image_path"], row["processed_sha256"], row["duplicate_group_id"]
        ):
            raise ValueError(f"Danh sách 75 query không khớp manifest, query_id={ident}.")
        judgment = judgments[ident]
        labels, complete = judgment["labels"], judgment["complete"]
        if type(complete) is not bool or (
            labels is not None and (not isinstance(labels, dict) or not labels.keys() <= gallery.keys()
                                    or any(type(v) is not int or v not in (0, 1) for v in labels.values()))
        ):
            raise ValueError(f"Judgment không hợp lệ, query_id={ident}.")
        if related:
            if (
                judgment["method"] != "species_proxy" or not complete
                or labels != {key: int(key in related) for key in gallery}
            ):
                raise ValueError(f"Nhãn cùng loài sai, query_id={ident}.")
            positives.update((ident, key) for key in related)
        else:
            if labels is None:
                if complete or judgment["method"] != "visual_pending":
                    raise ValueError(f"Trạng thái chờ chấm không hợp lệ, query_id={ident}.")
            elif (judgment["method"] != "visual_adjudicated" or not labels
                  or complete != (labels.keys() == gallery.keys())):
                raise ValueError(f"Trạng thái phiếu thị giác không hợp lệ, query_id={ident}.")
            visual_coverage[ident] = len(labels or {})

    listed = [(row["query_id"], row["gallery_image_id"]) for row in csv_rows(handoff / "same_species_relevant.csv")]
    if len(listed) != len(positives) or set(listed) != positives or cohorts != {SAME: 66, VISUAL: 9}:
        raise ValueError("Số lượng cohort hoặc danh sách cặp cùng loài không khớp.")

    database = SQLiteGallery(sqlite_path, lock["sqlite_sha256"], gallery)
    decoder = PillowImageDecoder()
    for ident, entry in gallery.items():
        issue = _check_image(media, entry, decoder)
        if issue:
            raise ValueError(f"Ảnh gallery không hợp lệ, image_id={ident}: {issue}.")
    excluded = []
    for ident, entry in query_manifest.items():
        issue = _check_image(media, entry, decoder)
        if issue:
            excluded.append({"query_id": ident, "cohort": enrolled[ident]["cohort"], "reason": issue})
    return {
        "status": "PASS", "scope": "input preflight only", "mode": "REAL", "dataset": "REAL",
        "sqlite_sha256": database.sha256, "sqlite_source_commit": lock["sqlite_source_commit"],
        "verified_hashes": {key: record[1] for key, record in locked_paths.items()},
        "gallery_images": database.image_count, "gallery_species": database.species_n,
        "feature_vectors": {name: {"count": database.image_count, "dimension": dimension}
                            for name, _, _, dimension in FEATURES},
        "enrolled": len(enrolled), "cohorts": dict(cohorts), "query_inputs_ok": len(enrolled) - len(excluded),
        "excluded_inputs": excluded, "same_species_positive_pairs": len(positives),
        "same_species_judged_pairs": cohorts[SAME] * len(gallery),
        "visual_judged_pairs_by_query": visual_coverage,
        "split_check": split["status"], "missing_duplicate_group_n": len(split["missing_duplicate_group"]),
        "known_duplicate_groups_selected_n": len(known),
        "execution": "BLOCKED", "execution_reason": "INTEGRATION_REQUIRED",
    }
