"""Persistent Qdrant knowledge base with local FastEmbed vectors."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient, models

from revy.config import settings


class LocalFastEmbed(Embeddings):
    """Small local embedding model; document text is not sent to an embedding API."""

    def __init__(self, model_name: str = settings.embedding_model) -> None:
        from fastembed import TextEmbedding

        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def _client() -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def _store(client: QdrantClient, embeddings: Embeddings) -> QdrantVectorStore:
    if not client.collection_exists(settings.qdrant_collection):
        dimension = len(embeddings.embed_query("revy vector dimension probe"))
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
        )
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection,
        embedding=embeddings,
    )


def _split_documents(documents: Iterable[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=160)
    return splitter.split_documents(list(documents))


def ingest_text(text: str, source_name: str, metadata: dict | None = None) -> int:
    if not text.strip():
        raise ValueError("No text was extracted from the reference document.")
    docs = [Document(page_content=text, metadata={"source": source_name, **(metadata or {})})]
    chunks = _split_documents(docs)
    client = _client()
    embeddings = LocalFastEmbed()
    try:
        store = _store(client, embeddings)
        store.add_documents(chunks)
        return len(chunks)
    finally:
        client.close()


def retrieve_context(query: str, k: int = 5) -> list[tuple[Document, float]]:
    client = _client()
    if not client.collection_exists(settings.qdrant_collection):
        client.close()
        return []
    embeddings = LocalFastEmbed()
    try:
        store = QdrantVectorStore(
            client=client,
            collection_name=settings.qdrant_collection,
            embedding=embeddings,
        )
        return store.similarity_search_with_score(query, k=k)
    finally:
        client.close()


def ingest_directory(directory: Path) -> int:
    """Index Markdown and text knowledge files shipped with the repository."""
    total = 0
    for path in sorted(directory.glob("**/*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        total += ingest_text(path.read_text(encoding="utf-8"), path.name, {"path": str(path)})
    return total
