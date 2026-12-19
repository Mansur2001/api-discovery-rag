"""FastAPI service for API discovery, vector search, and LLM recommendations."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from config import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from llm_provider import fetch_available_models, llm_status
from pipeline import DiscoveryService, serialize_search_result


def _skip_startup() -> bool:
    return os.getenv("DISCOVERY_SKIP_STARTUP", "").strip().lower() in {"1", "true", "yes"}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language API search query")
    top_k: int = Field(DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K)
    category: Optional[str] = None
    include_explanations: bool = True
    model: Optional[str] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not _skip_startup():
        app.state.service = DiscoveryService()
    yield


app = FastAPI(
    title="API Discovery RAG",
    description=(
        "Semantic API discovery with baseline similarity ranking, "
        "QoS-aware TOPSIS ranking, and optional OpenAI-compatible LLM explanations."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


def get_service() -> DiscoveryService:
    service = getattr(app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Discovery service is not ready")
    return service


@app.get("/health")
def health() -> dict[str, Any]:
    return get_service().health()


@app.get("/categories")
def categories() -> dict[str, Any]:
    service = get_service()
    return {"categories": service.categories, "count": len(service.categories)}


@app.get("/models")
def models() -> dict[str, Any]:
    return {"models": fetch_available_models(), "llm": llm_status()}


@app.get("/apis/{api_id}")
def get_api(api_id: str) -> dict[str, Any]:
    service = get_service()
    record = service.qos_map.get(api_id) or service.no_qos_map.get(api_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"API '{api_id}' not found")
    payload = {
        "api_id": record.api_id,
        "category": record.category,
        "name": record.name,
        "description": record.description,
        "method": record.method,
        "url": record.url,
        "file": record.file,
        "tool": record.tool,
    }
    if record.qos is not None:
        payload["qos"] = {
            "rt_ms": record.qos.rt_ms,
            "tp_rps": record.qos.tp_rps,
            "availability": record.qos.availability,
            "valid_qos": record.qos.valid_qos,
        }
    return payload


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    """Vector search plus baseline and QoS-aware ranking."""
    result = get_service().search(
        query=request.query.strip(),
        top_k=request.top_k,
        category=request.category,
        include_explanations=request.include_explanations,
        model=request.model,
    )
    return serialize_search_result(result)


@app.post("/recommend")
def recommend(request: SearchRequest) -> dict[str, Any]:
    """Search and always include ranking explanations (LLM or retrieval-only)."""
    request.include_explanations = True
    return search(request)


@app.get("/search")
def search_get(
    query: str = Query(..., min_length=1),
    top_k: int = Query(DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K),
    category: Optional[str] = None,
    include_explanations: bool = True,
    model: Optional[str] = None,
) -> dict[str, Any]:
    return search(
        SearchRequest(
            query=query,
            top_k=top_k,
            category=category,
            include_explanations=include_explanations,
            model=model,
        )
    )
