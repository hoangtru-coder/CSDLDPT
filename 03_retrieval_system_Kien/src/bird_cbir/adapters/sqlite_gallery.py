"""Read the verified CSDLDPT gallery without attaching an extractor version."""
from collections.abc import Mapping
from contextlib import closing
from hashlib import file_digest
from math import isfinite
from pathlib import Path
import sqlite3
from struct import unpack
from types import MappingProxyType

from ..models import FeatureRecord, FeatureSpec, FeatureState, FeatureValue, GallerySnapshot, Problem
from ..validators import spec_issue, validate_bundle


FEATURES = (
    ("hsv", "feature_hsv", "histogram_blob", 128),
    ("lbp", "feature_lbp", "histogram_blob", 59),
    ("hu", "feature_hu_moments", "vector_blob", 7),
    ("glcm", "feature_glcm", "vector_blob", 6),
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def readonly_connection(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        connection.execute("PRAGMA query_only=ON")
    except sqlite3.Error:
        connection.close()
        raise
    connection.row_factory = sqlite3.Row
    return connection


def decode_vector(blob: bytes, dimension: int) -> tuple[float, ...]:
    if not isinstance(blob, bytes) or len(blob) != 4 * dimension:
        raise ValueError("BLOB float32 sai kích thước.")
    values = unpack(f"<{dimension}f", blob)
    if not all(map(isfinite, values)):
        raise ValueError("BLOB float32 có giá trị không hữu hạn.")
    return values


class SQLiteGallery:
    """Load and validate physical records independently of FeatureSpec approval."""

    def __init__(self, path: Path, expected_sha256: str, manifest: Mapping):
        if sha256_file(path) != expected_sha256:
            raise ValueError("SHA-256 SQLite không khớp hồ sơ đã khóa.")
        self.sha256 = expected_sha256
        with closing(readonly_connection(path)) as connection:
            if [tuple(r) for r in connection.execute("PRAGMA integrity_check")] != [("ok",)]:
                raise ValueError("SQLite integrity_check thất bại.")
            if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
                raise ValueError("SQLite có vi phạm khóa ngoại.")
            rows = connection.execute(
                """SELECT i.image_id, i.cub_image_id, i.file_name, i.image_path, i.original_rel_path,
                          i.width, i.height, s.cub_class_id, s.species_name
                   FROM images AS i JOIN species AS s USING (species_id)"""
            ).fetchall()
            ids = {str(row["image_id"]) for row in rows}
            images_n = connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
            self.species_n = connection.execute("SELECT COUNT(*) FROM species").fetchone()[0]
            if len(ids) != len(rows) or images_n != len(ids) or ids != set(manifest):
                raise ValueError("Tập ID SQLite khác gallery manifest.")
            if self.species_n != len({r["cub_class_id"] for r in rows}):
                raise ValueError("SQLite có loài không ánh xạ vào ảnh gallery.")
            for row in rows:
                entry = manifest[str(row["image_id"])]
                actual = tuple(str(row[k]) for k in ("cub_image_id", "file_name", "image_path", "original_rel_path",
                                                      "width", "height", "cub_class_id", "species_name"))
                expected = tuple(entry[k] for k in ("original_image_id", "file_name", "image_path", "original_rel_path",
                                                      "processed_width", "processed_height", "species_id", "species_name"))
                if actual != expected:
                    raise ValueError(f"SQLite khác manifest tại image_id={row['image_id']}.")
            groups = {ident: {} for ident in ids}
            for name, table, column, dimension in FEATURES:
                declared = "7" if name == "hu" else "vector_dim"
                seen = set()
                for ident, blob, declared_dimension in connection.execute(
                    f"SELECT image_id, {column}, {declared} FROM {table}"
                ):
                    ident = str(ident)
                    if ident in seen or ident not in ids or dimension != declared_dimension:
                        raise ValueError(f"Hàng {name} không khớp ID hoặc chiều, image_id={ident}.")
                    seen.add(ident)
                    groups[ident][name] = FeatureValue(FeatureState.OK, decode_vector(blob, dimension))
                if seen != ids:
                    raise ValueError(f"Thiếu hàng đặc trưng {name}.")
        if sha256_file(path) != expected_sha256:
            raise ValueError("SQLite thay đổi trong khi đọc.")
        self._rows = tuple((key, MappingProxyType(dict(manifest[key])), MappingProxyType(groups[key]))
                           for key in sorted(ids))

    @property
    def image_count(self) -> int:
        return len(self._rows)

    def bind(self, spec: FeatureSpec, snapshot_id: str, *, extraction_metadata=None) -> "SQLiteRepository":
        """Build a RepositoryPort after the caller verifies snapshot/spec and parity."""
        if (not isinstance(spec, FeatureSpec) or spec_issue(spec) or spec.contract_version != 2
                or spec.feature_version.startswith("mock-") or not isinstance(snapshot_id, str)
                or not snapshot_id.strip() or any(spec.groups[name].encoding != "histogram_l1"
                                                for name in ("hsv", "lbp"))
                or spec.groups["hu"].encoding != "hu_signed_log"):
            raise ValueError("FeatureSpec REAL không tương thích cách lưu SQLite.")
        if extraction_metadata is not None and set(extraction_metadata) != {key for key, _, _ in self._rows}:
            raise ValueError("Extraction manifest IDs do not match SQLite.")
        records = []
        for ident, row, groups in self._rows:
            extra = {"seg_method": "UNKNOWN"}
            if extraction_metadata is not None:
                extra = extraction_metadata[ident]
                if (
                    (extra["image_id"], extra["sha256"], extra["feature_version"], extra["status"], extra["reason"],
                     extra["image_name"], extra["image_path"], extra["cub_image_id"])
                    != (ident, row["processed_sha256"], spec.feature_version, "OK", None,
                        row["file_name"], row["image_path"], row["original_image_id"])
                    or extra["seg_method"] not in ("ELLIPSE", "COMPONENT")
                    or (extra.get("quality_flags") == ["ELLIPSE_FALLBACK"]) != (extra["seg_method"] == "ELLIPSE")
                ):
                    raise ValueError(f"Extraction manifest metadata differs for image_id={ident}.")
            record = FeatureRecord(
                image_id=ident, species_label=row["species_id"], image_uri=row["image_path"],
                content_sha256=row["processed_sha256"], feature_version=spec.feature_version,
                contract_version=2, groups=groups,
                metadata={"cub_image_id": row["original_image_id"], "species_name": row["species_name"],
                          "duplicate_group": row["duplicate_group_id"] or None, **extra},
            )
            validated = validate_bundle(record, spec, mode="REAL")
            if isinstance(validated, Problem) or any(g.state != FeatureState.OK for g in validated.groups.values()):
                raise ValueError(f"SQLite có vector không đạt FeatureSpec, image_id={ident}.")
            records.append(record)
        return SQLiteRepository(GallerySnapshot(snapshot_id, spec, tuple(records), contract_version=2))


class SQLiteRepository:
    """Serve the same immutable, already verified snapshot for each profile."""

    def __init__(self, snapshot: GallerySnapshot):
        self._snapshot = snapshot

    def open_snapshot(self, expected_version: str) -> GallerySnapshot | Problem:
        if expected_version != self._snapshot.spec.feature_version:
            return Problem("REAL", "VERSION_MISMATCH", "Feature version không khớp snapshot.", contract_version=2)
        return self._snapshot
