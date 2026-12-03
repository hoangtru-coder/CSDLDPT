"""Validate upload bytes and prepare one decoded query for the extractor."""
from hashlib import sha256
from io import BytesIO
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from .models import DecodedImage, Problem, QueryInput, Upload
from .ports import ImageDecoder
from .validators import nonempty_string

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class PillowImageDecoder:
    """Decode single-frame JPEG and PNG using original orientation and channels."""

    def decode(self, payload: bytes) -> DecodedImage | Problem:
        if payload.startswith(PNG_SIGNATURE):
            expected = "PNG"
        elif payload.startswith(b"\xff\xd8"):
            expected = "JPEG"
        else:
            return Problem("MOCK", "UNSUPPORTED_IMAGE", "Chỉ hỗ trợ JPEG hoặc PNG.")
        try:
            with Image.open(BytesIO(payload), formats=[expected]) as image:
                width, height = image.size
                if width * height > MAX_PIXELS:
                    return Problem("MOCK", "INVALID_IMAGE", "Ảnh vượt số pixel cho phép.")
                if getattr(image, "n_frames", 1) != 1 or getattr(image, "is_animated", False):
                    return Problem("MOCK", "UNSUPPORTED_IMAGE", "Chỉ hỗ trợ ảnh đơn khung.")
                image.verify()
            with Image.open(BytesIO(payload), formats=[expected]) as image:
                image.load()
                return DecodedImage(image.copy(), expected, width, height)
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError, SyntaxError, ValueError):
            return Problem("MOCK", "INVALID_IMAGE", "Không giải mã được ảnh.")


def prepare(upload: Upload, decoder: ImageDecoder, *, query_id: str | None = None, mode="MOCK") -> QueryInput | Problem:
    query_id = query_id or uuid4().hex
    payload = upload.raw_bytes
    if not isinstance(payload, bytes) or not payload or len(payload) > MAX_UPLOAD_BYTES:
        return Problem(mode, "INVALID_IMAGE", "Kích thước hoặc dữ liệu upload không hợp lệ.", query_id)
    if upload.source_image_id is not None and not nonempty_string(upload.source_image_id):
        return Problem(mode, "INVALID_IMAGE", "Source ID không hợp lệ.", query_id)
    try:
        decoded = decoder.decode(payload)
    except OSError:
        return Problem(mode, "INVALID_IMAGE", "Không giải mã được ảnh.", query_id)
    if isinstance(decoded, Problem):
        return decoded
    if not isinstance(decoded, DecodedImage) or decoded.original_format not in ("PNG", "JPEG"):
        return Problem(mode, "UNSUPPORTED_IMAGE", "Kiểu ảnh đã giải mã không được hỗ trợ.", query_id)
    if (
        type(decoded.width) is not int or type(decoded.height) is not int
        or min(decoded.width, decoded.height) <= 0 or decoded.width * decoded.height > MAX_PIXELS
    ):
        return Problem(mode, "INVALID_IMAGE", "Kích thước ảnh đã giải mã không hợp lệ.", query_id)
    fingerprint = sha256(payload).hexdigest()
    return QueryInput(
        query_id=query_id, image_uri=f"{mode.lower()}://upload/{fingerprint}", content_sha256=fingerprint,
        original_format=decoded.original_format, original_width=decoded.width, original_height=decoded.height,
        raw_bytes=payload, decoded_image=decoded, source_image_id=upload.source_image_id,
    )
