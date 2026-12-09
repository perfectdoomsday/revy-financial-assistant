"""Upload validation helpers. Never trust the browser-provided filename or MIME type."""
from __future__ import annotations

import io
from pathlib import Path

from PIL import Image

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}
PDF_MAGIC = b"%PDF-"
IMAGE_FORMATS = {
    ".png": {"PNG"},
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".webp": {"WEBP"},
    ".tif": {"TIFF"},
    ".tiff": {"TIFF"},
}


class UnsafeUploadError(ValueError):
    """Raised when an uploaded file fails basic safety checks."""


def validate_upload(filename: str, payload: bytes, max_bytes: int) -> str:
    """Return normalized extension after checking size, extension and file signature."""
    extension = Path(filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise UnsafeUploadError(
            f"Unsupported file type '{extension or 'unknown'}'. Upload PDF, PNG, JPG, JPEG, WEBP, TIF or TIFF."
        )
    if not payload:
        raise UnsafeUploadError("The uploaded file is empty.")
    if len(payload) > max_bytes:
        raise UnsafeUploadError(f"File exceeds the {max_bytes // (1024 * 1024)} MB upload limit.")

    if extension == ".pdf":
        if not payload.startswith(PDF_MAGIC):
            raise UnsafeUploadError("The file extension says PDF, but the PDF signature is missing.")
    else:
        try:
            image = Image.open(io.BytesIO(payload))
            if image.width * image.height > 50_000_000:
                raise UnsafeUploadError("Image dimensions are too large (limit: 50 megapixels).")
            if image.format not in IMAGE_FORMATS[extension]:
                raise UnsafeUploadError("The image content does not match the file extension.")
            image.verify()
        except UnsafeUploadError:
            raise
        except Exception as exc:
            raise UnsafeUploadError("The uploaded image is invalid or its file signature does not match.") from exc
    return extension
