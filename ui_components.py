"""Reusable Streamlit UI components for the API Discovery dashboard."""

import streamlit as st

from config import DEFAULT_TOP_K, MAX_TOP_K, MIN_TOP_K
from llm_provider import llm_status
from ranker import BaselineRankedResult, QoSRankedResult

METHOD_COLORS = {
    "GET": "#28a745",
    "POST": "#007bff",
    "PUT": "#fd7e14",
    "PATCH": "#6f42c1",
    "DELETE": "#dc3545",
}


def render_sidebar(categories: list[str], available_models: list[dict]) -> dict:
    """Render the sidebar with all controls.

    Returns dict with: query, model_id, top_k, category, search_clicked
    """
    status = llm_status()
    with st.sidebar:
        st.title("API Discovery RAG")
        st.markdown("---")

        query = st.text_input(
            "Search for APIs",
            placeholder="e.g., weather forecast API",
        )

        st.markdown("#### LLM")
        model_id = None
        if not status["enabled"]:
            st.info(status["reason"])
            st.caption("Search and ranking still work without an LLM.")
            model_id = "retrieval-only"
        elif not available_models:
            st.warning("No models returned by the configured LLM endpoint.")
            model_id = status["model"]
            st.caption(f"Using configured model `{model_id}`")
        else:
            model_options = {m["display_name"]: m["model_id"] for m in available_models}
            default_model = status["model"]
            labels = list(model_options.keys())
            default_index = 0
            for i, label in enumerate(labels):
                if model_options[label] == default_model:
                    default_index = i
                    break
            selected_display_name = st.selectbox(
                "Select Model",
                options=labels,
                index=default_index,
                label_visibility="collapsed",
            )
            model_id = model_options[selected_display_name]
            st.caption(status["reason"])
            st.caption(f"Model: `{model_id}`")

        st.markdown("---")

        top_k = st.slider(
            "Number of results (Top-K)",
            min_value=MIN_TOP_K,
            max_value=MAX_TOP_K,
            value=DEFAULT_TOP_K,
        )

        category_options = ["All Categories"] + categories
        category = st.selectbox("Filter by Category", options=category_options)
        if category == "All Categories":
            category = None

        st.markdown("---")
        search_clicked = st.button("Search", type="primary", width="stretch")

    return {
        "query": query,
        "model_id": model_id,
        "top_k": top_k,
        "category": category,
        "search_clicked": search_clicked,
    }


def _method_badge(method: str) -> str:
    """Return an HTML badge for the HTTP method."""
    color = METHOD_COLORS.get(method, "#6c757d")
    return (
        f'<span style="background-color:{color};color:white;padding:2px 8px;'
        f'border-radius:4px;font-size:0.75em;font-weight:bold;">{method}</span>'
    )


def _score_bar(score: float, label: str, max_val: float = 1.0) -> str:
    """Return an HTML progress bar for a score."""
    pct = min(100, max(0, (score / max_val) * 100))
    return (
        f'<div style="margin:2px 0;">'
        f'<span style="font-size:0.8em;">{label}: {score:.4f}</span>'
        f'<div style="background:#e9ecef;border-radius:4px;height:8px;margin-top:2px;">'
        f'<div style="background:#007bff;width:{pct:.0f}%;height:100%;border-radius:4px;">'
        f"</div></div></div>"
    )


def render_baseline_card(result: BaselineRankedResult) -> None:
    """Render a single baseline result card."""
    with st.container():
        st.markdown(
            f"**#{result.rank}** &nbsp; {result.name} &nbsp; "
            f"{_method_badge(result.method)} &nbsp; "
            f'<span style="background:#e9ecef;padding:2px 8px;border-radius:4px;'
            f'font-size:0.75em;">{result.category}</span>',
            unsafe_allow_html=True,
        )
        st.markdown(_score_bar(result.similarity_score, "Similarity"), unsafe_allow_html=True)

        with st.expander("Details"):
            st.markdown(f"**Description:** {result.description}")
            st.markdown(f"**URL:** `{result.url}`")
            st.markdown(f"**API ID:** `{result.api_id}`")

        st.markdown(
            "<hr style='margin:8px 0;border:none;border-top:1px solid #eee;'>",
            unsafe_allow_html=True,
        )


def render_qos_card(result: QoSRankedResult) -> None:
    """Render a single QoS-aware result card."""
    with st.container():
        st.markdown(
            f"**#{result.rank}** &nbsp; {result.name} &nbsp; "
            f"{_method_badge(result.method)} &nbsp; "
            f'<span style="background:#e9ecef;padding:2px 8px;border-radius:4px;'
            f'font-size:0.75em;">{result.category}</span>',
            unsafe_allow_html=True,
        )

        st.markdown(_score_bar(result.topsis_score, "TOPSIS Score"), unsafe_allow_html=True)
        st.markdown(_score_bar(result.similarity_score, "Similarity"), unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            if result.rt_ms is not None:
                st.metric("Latency", f"{result.rt_ms:.2f} ms")
            else:
                st.metric("Latency", "N/A")
        with c2:
            if result.tp_rps is not None:
                st.metric("Throughput", f"{result.tp_rps:.2f} rps")
            else:
                st.metric("Throughput", "N/A")
        with c3:
            if result.availability is not None:
                st.metric("Availability", f"{result.availability * 100:.1f}%")
            else:
                st.metric("Availability", "N/A")

        if not result.valid_qos:
            st.caption("*QoS data may be incomplete for this API")

        with st.expander("Details"):
            st.markdown(f"**Description:** {result.description}")
            st.markdown(f"**URL:** `{result.url}`")
            st.markdown(f"**API ID:** `{result.api_id}`")

        st.markdown(
            "<hr style='margin:8px 0;border:none;border-top:1px solid #eee;'>",
            unsafe_allow_html=True,
        )


def render_llm_explanation(explanation: str, model_id: str, mode: str) -> None:
    """Render the LLM explanation in a styled container."""
    title = "Baseline Analysis" if mode == "baseline" else "QoS-Aware Analysis"

    st.markdown(f"### {title}")
    st.markdown(
        f'<span style="background:#f0f0f0;padding:4px 12px;border-radius:12px;'
        f'font-size:0.8em;">Powered by {model_id}</span>',
        unsafe_allow_html=True,
    )
    st.markdown("")

    warning_prefixes = (
        "Error:",
        "LLM",
        "Error generating",
    )
    if explanation.startswith(warning_prefixes):
        st.warning(explanation)
    else:
        st.info(explanation)


def render_side_by_side(
    baseline_results: list[BaselineRankedResult],
    baseline_explanation: str,
    qos_results: list[QoSRankedResult],
    qos_explanation: str,
    model_id: str,
) -> None:
    """Main layout: two columns side by side with pagination."""
    results_per_page = 5

    if "baseline_page" not in st.session_state:
        st.session_state.baseline_page = 0
    if "qos_page" not in st.session_state:
        st.session_state.qos_page = 0

    baseline_total_pages = max(1, (len(baseline_results) + results_per_page - 1) // results_per_page)
    qos_total_pages = max(1, (len(qos_results) + results_per_page - 1) // results_per_page)

    st.session_state.baseline_page = min(st.session_state.baseline_page, baseline_total_pages - 1)
    st.session_state.qos_page = min(st.session_state.qos_page, qos_total_pages - 1)

    col1, col2 = st.columns(2)

    with col1:
        render_llm_explanation(baseline_explanation, model_id, "baseline")
        st.markdown("---")
        st.markdown("#### Ranked by Similarity")

        start_idx = st.session_state.baseline_page * results_per_page
        end_idx = start_idx + results_per_page
        page_results = baseline_results[start_idx:end_idx]

        for result in page_results:
            render_baseline_card(result)

        if len(baseline_results) > results_per_page:
            st.markdown("---")
            pcol1, pcol2, pcol3 = st.columns([1, 2, 1])
            with pcol1:
                if st.button(
                    "← Prev",
                    key="baseline_prev",
                    disabled=st.session_state.baseline_page == 0,
                ):
                    st.session_state.baseline_page -= 1
                    st.rerun()
            with pcol2:
                st.markdown(
                    f'<div style="text-align:center;padding:8px;">Page {st.session_state.baseline_page + 1} of {baseline_total_pages}</div>',
                    unsafe_allow_html=True,
                )
            with pcol3:
                if st.button(
                    "Next →",
                    key="baseline_next",
                    disabled=st.session_state.baseline_page >= baseline_total_pages - 1,
                ):
                    st.session_state.baseline_page += 1
                    st.rerun()

    with col2:
        render_llm_explanation(qos_explanation, model_id, "qos")
        st.markdown("---")
        st.markdown("#### Ranked by TOPSIS (QoS-Aware)")

        start_idx = st.session_state.qos_page * results_per_page
        end_idx = start_idx + results_per_page
        page_results = qos_results[start_idx:end_idx]

        for result in page_results:
            render_qos_card(result)

        if len(qos_results) > results_per_page:
            st.markdown("---")
            pcol1, pcol2, pcol3 = st.columns([1, 2, 1])
            with pcol1:
                if st.button(
                    "← Prev",
                    key="qos_prev",
                    disabled=st.session_state.qos_page == 0,
                ):
                    st.session_state.qos_page -= 1
                    st.rerun()
            with pcol2:
                st.markdown(
                    f'<div style="text-align:center;padding:8px;">Page {st.session_state.qos_page + 1} of {qos_total_pages}</div>',
                    unsafe_allow_html=True,
                )
            with pcol3:
                if st.button(
                    "Next →",
                    key="qos_next",
                    disabled=st.session_state.qos_page >= qos_total_pages - 1,
                ):
                    st.session_state.qos_page += 1
                    st.rerun()

    st.markdown("---")
    st.markdown(
        f'<div style="text-align:center;padding:8px;background:#f8f9fa;'
        f'border-radius:8px;">'
        f"<strong>Active Model:</strong> {model_id}</div>",
        unsafe_allow_html=True,
    )


def render_error(message: str, context: str = "") -> None:
    """Show an error message with optional technical context."""
    st.error(message)
    if context:
        with st.expander("Technical Details"):
            st.code(context)


def render_no_results() -> None:
    """Show a message when no results are found."""
    st.info(
        "No APIs found matching your query. Try a different search term or remove the category filter."
    )
