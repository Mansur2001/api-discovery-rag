"""Optional ChromaDB vector store used when local ML dependencies are installed."""

from __future__ import annotations

from typing import Any

from config import CHROMA_PERSIST_DIR, EMBEDDING_MODEL_NAME
from data_loader import APIRecord
from retrieval import RetrievalResult

COLLECTION_NAME = "api_discovery"
INDEX_BATCH_SIZE = 500


class VectorStore:
    """Manages a ChromaDB collection for API embeddings."""

    backend_name = "chroma"

    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
        embedding_function: Any = None,
        client: Any = None,
        collection_name: str = COLLECTION_NAME,
    ):
        try:
            import chromadb
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )
        except ImportError as exc:
            raise ImportError(
                "Chroma retrieval requires the local extra: "
                "pip install -r requirements-local.txt"
            ) from exc

        self._collection_name = collection_name
        self._ef = embedding_function or SentenceTransformerEmbeddingFunction(
            model_name=model_name
        )
        self._client = client or chromadb.PersistentClient(path=persist_dir)
        self._collection = self._open_collection()

    def _open_collection(self):
        return self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self._collection.count()

    def index_exists(self) -> bool:
        return self.count() > 0

    def is_complete(self, expected_count: int) -> bool:
        return self.count() == expected_count

    def build_index(
        self,
        records: list[APIRecord],
        progress_callback=None,
    ) -> None:
        total = len(records)
        if total == 0:
            return

        for start in range(0, total, INDEX_BATCH_SIZE):
            end = min(start + INDEX_BATCH_SIZE, total)
            batch = records[start:end]
            self._collection.upsert(
                ids=[record.api_id for record in batch],
                documents=[record.embedding_text for record in batch],
                metadatas=[
                    {
                        "category": record.category,
                        "name": record.name,
                        "method": record.method,
                        "has_description": bool(record.description.strip()),
                    }
                    for record in batch
                ],
            )
            if progress_callback:
                progress_callback(end / total)

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        category_filter: str | None = None,
    ) -> list[RetrievalResult]:
        if not query_text.strip():
            return []

        collection_size = self.count()
        if collection_size == 0:
            return []

        n_results = min(max(top_k, 1), collection_size)
        where_filter = {"category": category_filter} if category_filter else None

        try:
            results = self._collection.query(
                query_texts=[query_text],
                n_results=n_results,
                where=where_filter,
                include=["distances"],
            )
        except Exception:
            return []

        if not results or not results["ids"] or not results["ids"][0]:
            return []

        retrieval_results = []
        for api_id, distance in zip(results["ids"][0], results["distances"][0]):
            similarity = max(0.0, 1.0 - float(distance))
            retrieval_results.append(
                RetrievalResult(api_id=api_id, similarity_score=similarity)
            )

        retrieval_results.sort(key=lambda item: item.similarity_score, reverse=True)
        return retrieval_results

    def reset(self) -> None:
        try:
            self._client.delete_collection(self._collection_name)
        except Exception:
            pass
        self._collection = self._open_collection()
