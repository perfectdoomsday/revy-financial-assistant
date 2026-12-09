import io

import pytest
from PIL import Image

from revy.security import UnsafeUploadError, validate_upload


def test_rejects_unsupported_extension():
    with pytest.raises(UnsafeUploadError):
        validate_upload("statement.exe", b"MZ", 1024)


def test_rejects_fake_pdf_signature():
    with pytest.raises(UnsafeUploadError):
        validate_upload("statement.pdf", b"not a pdf", 1024)


def test_rejects_oversized_file():
    with pytest.raises(UnsafeUploadError):
        validate_upload("statement.pdf", b"%PDF-" + b"x" * 100, 10)


def test_accepts_valid_png_signature():
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="PNG")
    assert validate_upload("statement.png", buffer.getvalue(), 1024 * 1024) == ".png"


def test_rejects_image_format_extension_mismatch():
    buffer = io.BytesIO()
    Image.new("RGB", (10, 10), "white").save(buffer, format="JPEG")
    with pytest.raises(UnsafeUploadError):
        validate_upload("statement.png", buffer.getvalue(), 1024 * 1024)
