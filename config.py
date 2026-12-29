"""Centralized configuration. Constants, paths, and environment loading."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
NO_QOS_PATH = DATA_DIR / "api_repo.no_qos.jsonl"
WITH_QOS_PATH = DATA_DIR / "api_repo.with_qos.jsonl"
CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db"))

# Embedding model (sentence-transformers, runs locally)
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

# Default retrieval/ranking settings
DEFAULT_TOP_K = 10
MAX_TOP_K = 50
MIN_TOP_K = 3

# TOPSIS weights (sum to 1.0)
TOPSIS_WEIGHTS = {
    "rt_ms": 0.25,
    "tp_rps": 0.25,
    "availability": 0.30,
    "similarity": 0.20,
}
TOPSIS_COST_CRITERIA = {"rt_ms"}

# OpenAI-compatible LLM defaults
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_AI_GATEWAY_BASE_URL = "https://ai-gateway.vercel.sh/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_AI_GATEWAY_MODEL = "openai/gpt-4o-mini"
DEFAULT_LLM_TIMEOUT = 60.0
LOCAL_DUMMY_API_KEY = "not-needed"

# Optional: Streamlit can call the FastAPI service instead of embedding locally
API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")

# Hosted default is BM25. Set RETRIEVAL_BACKEND=chroma when local extras are installed.
DEFAULT_RETRIEVAL_BACKEND = os.getenv("RETRIEVAL_BACKEND", "bm25")


def get_env(key: str, default: str = "") -> str:
    """Read an environment variable, then Streamlit secrets if already imported."""
    value = os.getenv(key, "")
    if value:
        return value
    if "streamlit" in sys.modules:
        try:
            import streamlit as st

            secret = st.secrets.get(key, "")
            if secret:
                return str(secret)
        except Exception:
            pass
    return default


def is_azure_endpoint(url: str) -> bool:
    """Return True when the URL points at Azure OpenAI or Azure AI Foundry."""
    lowered = url.strip().lower()
    return any(
        marker in lowered
        for marker in (
            "openai.azure.com",
            "services.ai.azure.com",
            "cognitiveservices.azure.com",
        )
    )


def normalize_base_url(url: str) -> str:
    """Normalize OpenAI-compatible and Azure OpenAI v1 base URLs."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        return ""
    if is_azure_endpoint(cleaned):
        if cleaned.endswith("/openai/v1"):
            return cleaned
        if cleaned.endswith("/openai"):
            return f"{cleaned}/v1"
        cleaned = cleaned.removesuffix("/v1")
        return f"{cleaned}/openai/v1"
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


@dataclass(frozen=True)
class LLMSettings:
    """Resolved LLM runtime settings."""

    enabled: bool
    base_url: str
    api_key: str
    model: str
    timeout: float
    reason: str


def get_llm_settings() -> LLMSettings:
    """Resolve provider settings from the current environment.

    Modes:
    - auto (default): use LLM_BASE_URL, else OPENAI_API_KEY / LLM_API_KEY,
      else retrieval-only fallback.
    - off / retrieval_only: never call an LLM.
    - on: require a configured endpoint or API key; otherwise stay retrieval-only.
    """
    mode = (get_env("LLM_MODE", "auto") or "auto").strip().lower()
    azure_endpoint = get_env("AZURE_OPENAI_ENDPOINT") or get_env("AZURE_AI_ENDPOINT")
    azure_key = get_env("AZURE_OPENAI_API_KEY") or get_env("AZURE_AI_KEY")
    azure_deployment = (
        get_env("AZURE_OPENAI_DEPLOYMENT")
        or get_env("LLM_MODEL", DEFAULT_LLM_MODEL)
        or DEFAULT_LLM_MODEL
    )
    gateway_key = get_env("AI_GATEWAY_API_KEY")
    base_url = get_env("LLM_BASE_URL", "")
    api_key = get_env("LLM_API_KEY") or get_env("OPENAI_API_KEY")
    model = get_env("LLM_MODEL", DEFAULT_LLM_MODEL) or DEFAULT_LLM_MODEL
    timeout_raw = get_env("LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT)) or str(DEFAULT_LLM_TIMEOUT)
    try:
        timeout = float(timeout_raw)
    except ValueError:
        timeout = DEFAULT_LLM_TIMEOUT

    if mode in {"off", "retrieval", "retrieval_only", "none", "false", "0"}:
        return LLMSettings(
            enabled=False,
            base_url="",
            api_key="",
            model=model,
            timeout=timeout,
            reason="LLM generation disabled (LLM_MODE=off). Retrieval-only mode is active.",
        )

    if gateway_key:
        gateway_model = get_env("LLM_MODEL") or DEFAULT_AI_GATEWAY_MODEL
        return LLMSettings(
            enabled=True,
            base_url=DEFAULT_AI_GATEWAY_BASE_URL,
            api_key=gateway_key,
            model=gateway_model,
            timeout=timeout,
            reason=f"Using Vercel AI Gateway model {gateway_model}",
        )

    if azure_endpoint and azure_key:
        resolved_url = normalize_base_url(azure_endpoint)
        return LLMSettings(
            enabled=True,
            base_url=resolved_url,
            api_key=azure_key,
            model=azure_deployment,
            timeout=timeout,
            reason=f"Using Azure OpenAI endpoint {resolved_url}",
        )

    if azure_endpoint and not azure_key:
        return LLMSettings(
            enabled=False,
            base_url="",
            api_key="",
            model=azure_deployment,
            timeout=timeout,
            reason=(
                "AZURE_OPENAI_ENDPOINT is set, but AZURE_OPENAI_API_KEY is missing. "
                "Retrieval-only mode is active."
            ),
        )

    if base_url:
        resolved_url = normalize_base_url(base_url)
        return LLMSettings(
            enabled=True,
            base_url=resolved_url,
            api_key=api_key or LOCAL_DUMMY_API_KEY,
            model=model,
            timeout=timeout,
            reason=f"Using OpenAI-compatible endpoint {resolved_url}",
        )

    if api_key:
        return LLMSettings(
            enabled=True,
            base_url=DEFAULT_OPENAI_BASE_URL,
            api_key=api_key,
            model=model,
            timeout=timeout,
            reason="Using OpenAI-compatible cloud API",
        )

    if mode in {"on", "llm", "openai", "true", "1"}:
        reason = (
            "LLM_MODE requests generation, but neither LLM_BASE_URL nor "
            "OPENAI_API_KEY / LLM_API_KEY is set. Retrieval-only mode is active."
        )
    else:
        reason = (
            "No LLM_BASE_URL or API key configured. "
            "Retrieval-only mode is active so the dashboard works without a paid key."
        )
    return LLMSettings(
        enabled=False,
        base_url="",
        api_key="",
        model=model,
        timeout=timeout,
        reason=reason,
    )
