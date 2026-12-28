"""Retrieval backends: default BM25 for hosted runs, optional Chroma locally."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from data_loader import APIRecord

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class RetrievalResult:
    api_id: str
    similarity_score: float


class Retriever(Protocol):
    backend_name: str

    def count(self) -> int: ...

    def is_complete(self, expected_count: int) -> bool: ...

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        category_filter: str | None = None,
    ) -> list[RetrievalResult]: ...


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def chroma_available() -> bool:
    """Return True when the optional local Chroma stack can be imported."""
    try:
        import chromadb  # noqa: F401
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


class BM25Index:
    """In-memory BM25 index over API embedding text. No extra packages required."""

    backend_name = "bm25"

    def __init__(
        self,
        records: list[APIRecord],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self._records = records
        self._k1 = k1
        self._b = b
        self._ids = [record.api_id for record in records]
        self._categories = [record.category for record in records]
        self._docs = [tokenize(record.embedding_text) for record in records]
        self._doc_len = [len(doc) for doc in self._docs]
        self._avgdl = (sum(self._doc_len) / len(self._docs)) if self._docs else 0.0
        self._tf = [Counter(doc) for doc in self._docs]
        self._df: Counter[str] = Counter()
        for counts in self._tf:
            self._df.update(counts.keys())
        self._n = len(self._docs)

    def count(self) -> int:
        return self._n

    def is_complete(self, expected_count: int) -> bool:
        return self._n == expected_count

    def index_exists(self) -> bool:
        return self._n > 0

    def query(
        self,
        query_text: str,
        top_k: int = 10,
        category_filter: str | None = None,
    ) -> list[RetrievalResult]:
        query_tokens = tokenize(query_text)
        if not query_tokens or self._n == 0:
            return []

        scored: list[tuple[float, str]] = []
        for index, term_counts in enumerate(self._tf):
            if category_filter and self._categories[index] != category_filter:
                continue
            score = self._score(query_tokens, term_counts, self._doc_len[index])
            if score > 0:
                scored.append((score, self._ids[index]))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[: max(top_k, 1)]
        max_score = top[0][0] or 1.0
        return [
            RetrievalResult(api_id=api_id, similarity_score=score / max_score)
            for score, api_id in top
        ]

    def _score(self, query_tokens: list[str], term_counts: Counter[str], doc_len: int) -> float:
        score = 0.0
        avgdl = self._avgdl or 1.0
        for term in query_tokens:
            freq = term_counts.get(term, 0)
            if freq == 0:
                continue
            df = self._df[term]
            idf = math.log(1.0 + (self._n - df + 0.5) / (df + 0.5))
            denom = freq + self._k1 * (1.0 - self._b + self._b * doc_len / avgdl)
            score += idf * (freq * (self._k1 + 1.0)) / denom
        return score
