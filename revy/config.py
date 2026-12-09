"""Centralized environment-backed configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    chat_model: str = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-20b")
    vision_model: str = os.getenv("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "20"))
    max_pdf_pages: int = int(os.getenv("MAX_PDF_PAGES", "100"))
    vision_pdf_pages: int = int(os.getenv("VISION_PDF_PAGES", "3"))
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    qdrant_path: Path = Path(os.getenv("QDRANT_PATH", str(PROJECT_ROOT / "data" / "qdrant")))
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "revy_finance_knowledge")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    langsmith_tracing: bool = _bool("LANGSMITH_TRACING", False)
    app_env: str = os.getenv("APP_ENV", "development")
    usage_db_path: Path = Path(os.getenv("USAGE_DB_PATH", str(PROJECT_ROOT / "data" / "usage.sqlite3")))
    max_context_chars: int = int(os.getenv("MAX_CONTEXT_CHARS", "16000"))
    max_document_chars: int = int(os.getenv("MAX_DOCUMENT_CHARS", "50000"))


settings = Settings()
