"""Streamlit app entry point. Wires the discovery pipeline into the dashboard."""

from __future__ import annotations

import traceback
from typing import Any, Optional

import httpx
import streamlit as st

from config import API_BASE_URL
from llm_provider import fetch_available_models
from pipeline import DiscoveryService
from ranker import BaselineRankedResult, QoSRankedResult
from ui_components import (
    render_error,
    render_no_results,
    render_side_by_side,
    render_sidebar,
)

st.set_page_config(
    page_title="API Discovery RAG",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading API discovery service...")
def init_service() -> DiscoveryService:
    """Load datasets and the local vector index. Cached across reruns."""
    service = DiscoveryService(auto_index=False)
    if not service.vector_store.is_complete(len(service.no_qos_records)):
        progress_bar = st.progress(0, text="Indexing APIs into vector database...")

        def update_progress(fraction: float) -> None:
            progress_bar.progress(fraction, text=f"Indexing... {fraction * 100:.0f}%")

        service.ensure_index(progress_callback=update_progress)
        progress_bar.empty()
    return service


def _api_get(path: str) -> Any:
    with httpx.Client(base_url=API_BASE_URL, timeout=60.0) as client:
        response = client.get(path)
        response.raise_for_status()
        return response.json()


def _api_search(payload: dict[str, Any]) -> dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=120.0) as client:
        response = client.post("/search", json=payload)
        response.raise_for_status()
        return response.json()


def _hydrate_results(payload: dict[str, Any]) -> dict[str, Any]:
    """Convert API JSON payloads back into ranking dataclasses for the UI."""
    return {
        "baseline_results": [
            BaselineRankedResult(**item) for item in payload.get("baseline_results", [])
        ],
        "qos_results": [QoSRankedResult(**item) for item in payload.get("qos_results", [])],
        "baseline_explanation": payload.get("baseline_explanation", ""),
        "qos_explanation": payload.get("qos_explanation", ""),
        "model_id": payload.get("model_id"),
    }


def run_local_pipeline(
    service: DiscoveryService,
    query: str,
    model_id: Optional[str],
    top_k: int,
    category_filter: Optional[str],
) -> dict[str, Any]:
    return service.search(
        query=query,
        top_k=top_k,
        category=category_filter,
        include_explanations=True,
        model=None if model_id in {None, "retrieval-only"} else model_id,
    )


def main() -> None:
    """Main Streamlit app function."""
    using_api = bool(API_BASE_URL)
    service = None
    categories: list[str] = []

    try:
        if using_api:
            health = _api_get("/health")
            categories = _api_get("/categories")["categories"]
            st.caption(
                f"Connected to API at `{API_BASE_URL}` · "
                f"{health.get('indexed_apis', 0)} indexed APIs"
            )
        else:
            service = init_service()
            categories = service.categories
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    except ValueError as exc:
        st.error(f"Data validation error: {exc}")
        st.stop()
    except Exception:
        render_error(
            "Failed to initialize the discovery service. "
            "If you are using the local index, try deleting chroma_db/ and restarting.",
            context=traceback.format_exc(),
        )
        st.stop()

    available_models = fetch_available_models()
    sidebar = render_sidebar(categories, available_models)

    st.markdown("# API Discovery Dashboard")
    st.markdown(
        "Search for APIs using natural language. "
        "Compare **Baseline** (similarity only) vs **QoS-Aware** (TOPSIS) rankings side by side."
    )
    st.markdown("---")

    if sidebar["search_clicked"]:
        query = sidebar["query"].strip()
        if not query:
            st.warning("Please enter a search query.")
            return

        st.session_state.baseline_page = 0
        st.session_state.qos_page = 0

        try:
            with st.spinner("Searching and ranking APIs..."):
                if using_api:
                    payload = _api_search(
                        {
                            "query": query,
                            "top_k": sidebar["top_k"],
                            "category": sidebar["category"],
                            "include_explanations": True,
                            "model": None
                            if sidebar["model_id"] in {None, "retrieval-only"}
                            else sidebar["model_id"],
                        }
                    )
                    results = _hydrate_results(payload)
                else:
                    results = run_local_pipeline(
                        service=service,
                        query=query,
                        model_id=sidebar["model_id"],
                        top_k=sidebar["top_k"],
                        category_filter=sidebar["category"],
                    )
            st.session_state.search_results = results
            st.session_state.search_error = None
        except Exception:
            st.session_state.search_results = None
            st.session_state.search_error = traceback.format_exc()

    if st.session_state.get("search_error"):
        render_error(
            "An unexpected error occurred. Please try again.",
            context=st.session_state.search_error,
        )
        return

    results = st.session_state.get("search_results")
    if results:
        if not results["baseline_results"] and not results["qos_results"]:
            render_no_results()
        else:
            render_side_by_side(
                baseline_results=results["baseline_results"],
                baseline_explanation=results["baseline_explanation"],
                qos_results=results["qos_results"],
                qos_explanation=results["qos_explanation"],
                model_id=results["model_id"] or "retrieval-only",
            )
    else:
        st.markdown(
            '<div style="text-align:center;padding:60px 20px;color:#6c757d;">'
            "<h3>Enter a query in the sidebar to discover APIs</h3>"
            "<p>Try queries like: <em>weather forecast</em>, "
            "<em>image recognition</em>, <em>payment processing</em>, "
            "<em>send SMS messages</em></p></div>",
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
