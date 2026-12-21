"""FastAPI service for the hosted dashboard, search, and recommendations."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from llm_provider import fetch_available_models, llm_status
from pipeline import DiscoveryService, available_backends, serialize_search_result

STATIC_DIR = Path(__file__).parent / "static"


def _skip_startup() -> bool:
    return os.getenv("DISCOVERY_SKIP_STARTUP", "").strip().lower() in {"1", "true", "yes"}


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Natural-language API search query")
    top_k: int = Field(DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K)
    category: str | None = None
    include_explanations: bool = True
    model: str | None = None
    retrieval_backend: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not _skip_startup():
        app.state.service = DiscoveryService()
    yield


app = FastAPI(
    title="API Discovery RAG",
    description=(
        "Semantic API discovery with baseline ranking, "
        "QoS-aware TOPSIS ranking, and optional OpenAI-compatible LLM explanations."
    ),
    version="2.1.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_service() -> DiscoveryService:
    service = getattr(app.state, "service", None)
    if service is None:
        if _skip_startup():
            raise HTTPException(status_code=503, detail="Discovery service is not ready")
        app.state.service = DiscoveryService()
        service = app.state.service
    return service


@app.get("/favicon.ico")
def favicon() -> RedirectResponse:
    return RedirectResponse(url="/static/favicon.svg")


@app.get("/")
def dashboard() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Dashboard is not available")
    return FileResponse(index_path)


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


@app.get("/backends")
def backends() -> dict[str, Any]:
    return {"backends": available_backends(), "default": "bm25"}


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
    """Retrieve candidates and return baseline plus QoS-aware rankings."""
    result = get_service().search(
        query=request.query.strip(),
        top_k=request.top_k,
        category=request.category,
        include_explanations=request.include_explanations,
        model=request.model,
        retrieval_backend=request.retrieval_backend,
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
    category: str | None = None,
    include_explanations: bool = True,
    model: str | None = None,
    retrieval_backend: str | None = None,
) -> dict[str, Any]:
    return search(
        SearchRequest(
            query=query,
            top_k=top_k,
            category=category,
            include_explanations=include_explanations,
            model=model,
            retrieval_backend=retrieval_backend,
        )
    )
