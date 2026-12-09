"""Document conversion and page rendering using Docling, with safe fallbacks."""
from __future__ import annotations

import io
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from revy.config import settings

logger = logging.getLogger(__name__)


@dataclass
class DocumentContent:
    text: str
    page_count: int | None
    parser: str
    warnings: list[str]


def _fallback_extract(path: Path, extension: str) -> tuple[str, int | None]:
    """Extract text without Docling if its conversion pipeline is unavailable."""
    if extension == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as pdf:
            if pdf.page_count > settings.max_pdf_pages:
                raise ValueError(f"PDF contains {pdf.page_count} pages; limit is {settings.max_pdf_pages}.")
            text = "\n\n".join(f"[Page {index + 1}]\n{page.get_text()}" for index, page in enumerate(pdf))
            return text, pdf.page_count
    if extension in {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff"}:
        return "[Image uploaded. OCR text is not available because Docling could not be loaded.]", 1
    if extension == ".txt":
        return path.read_text(encoding="utf-8", errors="replace"), 1
    raise RuntimeError("Docling is required to process this file type. Install the project requirements and retry.")


def extract_document(filename: str, payload: bytes) -> DocumentContent:
    """Convert PDF or image bytes to Markdown with Docling; fall back to PyMuPDF for PDFs."""
    extension = Path(filename).suffix.lower()
    warnings: list[str] = []
    if extension == ".pdf":
        import fitz

        try:
            with fitz.open(stream=payload, filetype="pdf") as preflight_pdf:
                if preflight_pdf.page_count > settings.max_pdf_pages:
                    raise ValueError(
                        f"PDF contains {preflight_pdf.page_count} pages; limit is {settings.max_pdf_pages}."
                    )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError("The PDF is invalid, encrypted, or could not be opened.") from exc
    with tempfile.NamedTemporaryFile(prefix="revy_", suffix=extension, delete=False) as temp:
        temp.write(payload)
        temp_path = Path(temp.name)
    try:
        try:
            from docling.document_converter import DocumentConverter

            converted = DocumentConverter().convert(str(temp_path))
            doc = converted.document
            text = doc.export_to_markdown()
            page_count = None
            try:
                page_count = len(doc.pages)
            except Exception:
                pass
            if extension == ".pdf" and page_count and page_count > settings.max_pdf_pages:
                raise ValueError(f"PDF contains {page_count} pages; limit is {settings.max_pdf_pages}.")
            return DocumentContent(
                text=(text or "")[: settings.max_document_chars],
                page_count=page_count,
                parser="Docling",
                warnings=warnings,
            )
        except ValueError:
            raise
        except Exception as exc:
            logger.exception("Docling conversion failed; trying fallback extraction")
            warnings.append(f"Docling conversion failed ({type(exc).__name__}); fallback extraction was used.")
            text, page_count = _fallback_extract(temp_path, extension)
            return DocumentContent(
                text=text[: settings.max_document_chars],
                page_count=page_count,
                parser="PyMuPDF fallback" if extension == ".pdf" else "fallback",
                warnings=warnings,
            )
    finally:
        temp_path.unlink(missing_ok=True)


def visual_pages(filename: str, payload: bytes, max_pages: int | None = None) -> list[bytes]:
    """Prepare JPEG pages for Groq vision. Groq currently accepts up to three images/request."""
    extension = Path(filename).suffix.lower()
    max_pages = min(max_pages or settings.vision_pdf_pages, 3)
    pages: list[bytes] = []
    if extension == ".pdf":
        import fitz

        with fitz.open(stream=payload, filetype="pdf") as pdf:
            for page in list(pdf)[:max_pages]:
                pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
                image = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
                pages.append(_compress_image(image))
    else:
        image = Image.open(io.BytesIO(payload)).convert("RGB")
        pages.append(_compress_image(image))
    return pages


def _compress_image(image: Image.Image) -> bytes:
    max_side = 2200
    if max(image.size) > max_side:
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=86, optimize=True)
    return buffer.getvalue()
