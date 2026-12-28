"""Shared discovery pipeline used by the FastAPI app and optional Streamlit UI."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from config import DEFAULT_RETRIEVAL_BACKEND, TOPSIS_COST_CRITERIA, TOPSIS_WEIGHTS
from data_loader import APIRecord, build_record_maps, get_categories, load_all_data
from llm_provider import (
    LLMAuthError,
    LLMError,
    RetrievalOnlyProvider,
    get_provider,
    llm_status,
)
from prompts import (
    build_baseline_prompt,
    build_qos_aware_prompt,
    build_retrieval_only_explanation,
)
from ranker import BaselineRankedResult, QoSRankedResult, rank_baseline, rank_qos_aware
from retrieval import BM25Index, Retriever, chroma_available


def available_backends() -> list[str]:
    backends = ["bm25"]
    if chroma_available():
        backends.append("chroma")
    return backends


def resolve_backend(requested: str | None = None) -> str:
    backend = (requested or DEFAULT_RETRIEVAL_BACKEND or "bm25").strip().lower()
    if backend == "chroma" and not chroma_available():
        return "bm25"
    if backend not in {"bm25", "chroma"}:
        return "bm25"
    return backend


class DiscoveryService:
    """Loads API data, maintains retrieval indexes, and runs search + ranking."""

    def __init__(
        self,
        retriever: Retriever | None = None,
        auto_index: bool = True,
        no_qos_records: list[APIRecord] | None = None,
        with_qos_records: list[APIRecord] | None = None,
        backend: str | None = None,
    ):
        if no_qos_records is None or with_qos_records is None:
            loaded_no_qos, loaded_with_qos = load_all_data()
            no_qos_records = no_qos_records or loaded_no_qos
            with_qos_records = with_qos_records or loaded_with_qos

        self.no_qos_records = no_qos_records
        self.with_qos_records = with_qos_records
        self.no_qos_map, self.qos_map = build_record_maps(
            self.no_qos_records, self.with_qos_records
        )
        self.categories = get_categories(self.no_qos_records)
        self.backend = resolve_backend(backend)
        self.retriever = retriever or self._build_retriever(self.backend)
        if auto_index:
            self.ensure_index()

    def _build_retriever(self, backend: str) -> Retriever:
        if backend == "chroma":
            from vector_store import VectorStore

            return VectorStore()
        return BM25Index(self.no_qos_records)

    def ensure_index(self, progress_callback=None) -> None:
        """Build the Chroma index when that backend is active and incomplete."""
        if getattr(self.retriever, "backend_name", "bm25") != "chroma":
            return
        expected = len(self.no_qos_records)
        if self.retriever.is_complete(expected):
            return
        if self.retriever.index_exists():
            self.retriever.reset()
        self.retriever.build_index(
            self.no_qos_records, progress_callback=progress_callback
        )

    def health(self) -> dict[str, Any]:
        status = llm_status()
        return {
            "status": "ok",
            "indexed_apis": self.retriever.count(),
            "dataset_size": len(self.no_qos_records),
            "categories": len(self.categories),
            "retrieval_backend": getattr(self.retriever, "backend_name", self.backend),
            "available_backends": available_backends(),
            "llm": status,
        }

    def search(
        self,
        query: str,
        top_k: int = 10,
        category: str | None = None,
        include_explanations: bool = True,
        model: str | None = None,
        retrieval_backend: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval, dual ranking, and optional LLM explanations."""
        retriever = self.retriever
        backend = resolve_backend(retrieval_backend or self.backend)
        if backend != getattr(retriever, "backend_name", backend):
            retriever = self._build_retriever(backend)
            if backend == "chroma":
                expected = len(self.no_qos_records)
                if not retriever.is_complete(expected):
                    if retriever.index_exists():
                        retriever.reset()
                    retriever.build_index(self.no_qos_records)

        retrieval_results = retriever.query(query, top_k, category)
        baseline_results = rank_baseline(retrieval_results, self.no_qos_map)
        qos_results = rank_qos_aware(
            retrieval_results, self.qos_map, TOPSIS_WEIGHTS, TOPSIS_COST_CRITERIA
        )

        provider = get_provider(model)
        llm_enabled = not isinstance(provider, RetrievalOnlyProvider)
        model_id = provider.model_id

        baseline_explanation = ""
        qos_explanation = ""
        if include_explanations:
            baseline_explanation = self._explain(
                provider, query, baseline_results, mode="baseline"
            )
            qos_explanation = self._explain(provider, query, qos_results, mode="qos")

        return {
            "query": query,
            "top_k": top_k,
            "category": category,
            "retrieval_backend": backend,
            "llm_enabled": llm_enabled,
            "model_id": model_id,
            "baseline_results": baseline_results,
            "qos_results": qos_results,
            "baseline_explanation": baseline_explanation,
            "qos_explanation": qos_explanation,
        }

    def _explain(
        self,
        provider,
        query: str,
        ranked_results: list[BaselineRankedResult] | list[QoSRankedResult],
        mode: str,
    ) -> str:
        if not ranked_results:
            return f'No APIs were found for the query: "{query}".'

        if isinstance(provider, RetrievalOnlyProvider):
            return build_retrieval_only_explanation(query, ranked_results, mode)

        available, reason = provider.is_available()
        if not available:
            return f"LLM unavailable: {reason}"

        prompt = (
            build_baseline_prompt(query, ranked_results)
            if mode == "baseline"
            else build_qos_aware_prompt(query, ranked_results)
        )
        try:
            return provider.generate(prompt)
        except LLMAuthError as exc:
            return f"LLM authentication error: {exc}"
        except LLMError as exc:
            return f"LLM error: {exc}"
        except Exception as exc:
            return f"Error generating explanation: {exc}"


def serialize_search_result(result: dict[str, Any]) -> dict[str, Any]:
    """Convert ranked dataclasses into JSON-serializable dictionaries."""
    payload = dict(result)
    payload["baseline_results"] = [asdict(item) for item in result["baseline_results"]]
    payload["qos_results"] = [asdict(item) for item in result["qos_results"]]
    return payload
