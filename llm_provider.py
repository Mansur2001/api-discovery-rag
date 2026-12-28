"""Provider-agnostic LLM interface for OpenAI-compatible servers and cloud APIs."""

from __future__ import annotations

from typing import Any

import httpx

from config import LLMSettings, get_llm_settings, is_azure_endpoint


class LLMError(Exception):
    """Base exception for LLM errors."""


class LLMAuthError(LLMError):
    """Invalid or missing credentials."""


class LLMConnectionError(LLMError):
    """Network or API connectivity errors."""


class LLMRateLimitError(LLMError):
    """Rate limit exceeded."""


class RetrievalOnlyProvider:
    """No-LLM fallback used when no endpoint or API key is configured."""

    def __init__(self, reason: str = ""):
        self._model_id = "retrieval-only"
        self._reason = reason or "Retrieval-only mode"

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> str:
        raise LLMError(
            "Retrieval-only mode does not generate LLM text. "
            "Configure LLM_BASE_URL or OPENAI_API_KEY / LLM_API_KEY to enable explanations."
        )

    def is_available(self) -> tuple[bool, str]:
        return True, self._reason

    def list_models(self) -> list[dict[str, str]]:
        return [{"model_id": self._model_id, "display_name": "Retrieval only (no LLM)"}]


class OpenAICompatibleProvider:
    """Chat-completions client for OpenAI, Ollama, llama.cpp, LM Studio, and similar servers."""

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ):
        if not base_url:
            raise LLMAuthError("LLM base URL is not set")
        if not model_id:
            raise LLMError("LLM model name is not set")
        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key or "not-needed"
        self._timeout = timeout
        self._client = client

    @property
    def model_id(self) -> str:
        return self._model_id

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if is_azure_endpoint(self._base_url):
            headers["api-key"] = self._api_key
        return headers

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        url = f"{self._base_url}{path}"
        try:
            if self._client is not None:
                response = self._client.request(method, url, headers=self._headers(), **kwargs)
            else:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.request(method, url, headers=self._headers(), **kwargs)
        except httpx.TimeoutException as exc:
            raise LLMConnectionError(f"LLM request timed out: {exc}") from exc
        except httpx.HTTPError as exc:
            raise LLMConnectionError(f"LLM connection error: {exc}") from exc

        if response.status_code in {401, 403}:
            raise LLMAuthError(f"LLM authentication failed: {response.text}")
        if response.status_code == 429:
            raise LLMRateLimitError(f"LLM rate limit exceeded: {response.text}")
        if response.status_code >= 400:
            detail = response.text
            try:
                payload = response.json()
                error = payload.get("error", payload)
                if isinstance(error, dict):
                    detail = error.get("message", detail)
                elif isinstance(error, str):
                    detail = error
            except Exception:
                pass
            raise LLMError(f"LLM error (status {response.status_code}): {detail}")
        return response

    def generate(
        self,
        prompt: str,
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> str:
        payload = {
            "model": self._model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful API recommendation assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        response = self._request("POST", "/chat/completions", json=payload)
        try:
            result = response.json()
        except Exception as exc:
            raise LLMError(f"LLM returned non-JSON content: {response.text}") from exc
        return _extract_message_content(result)

    def is_available(self) -> tuple[bool, str]:
        if not self._base_url:
            return False, "LLM base URL is not set"
        if not self._model_id:
            return False, "LLM model name is not set"
        return True, ""

    def list_models(self) -> list[dict[str, str]]:
        try:
            response = self._request("GET", "/models")
            payload = response.json()
        except LLMError:
            return [{"model_id": self._model_id, "display_name": self._model_id}]

        models: list[dict[str, str]] = []
        raw_models = payload.get("data", payload if isinstance(payload, list) else [])
        if isinstance(raw_models, list):
            for item in raw_models:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("id") or item.get("model") or item.get("name")
                if model_id:
                    models.append({"model_id": str(model_id), "display_name": str(model_id)})
        if not models:
            models.append({"model_id": self._model_id, "display_name": self._model_id})
        return models


def _extract_message_content(result: dict[str, Any]) -> str:
    choices = result.get("choices") or []
    if not choices:
        raise LLMError(f"Unexpected LLM response format: {result}")
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = message.get("content", choice.get("text", ""))
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        content = "".join(parts)
    if content is None:
        content = ""
    return str(content).strip()


def get_provider(
    model_id: str | None = None,
    settings: LLMSettings | None = None,
    client: httpx.Client | None = None,
) -> RetrievalOnlyProvider | OpenAICompatibleProvider:
    """Factory: return an OpenAI-compatible provider or the retrieval-only fallback."""
    resolved = settings or get_llm_settings()
    if not resolved.enabled:
        return RetrievalOnlyProvider(reason=resolved.reason)
    return OpenAICompatibleProvider(
        model_id=model_id or resolved.model,
        base_url=resolved.base_url,
        api_key=resolved.api_key,
        timeout=resolved.timeout,
        client=client,
    )


def fetch_available_models() -> list[dict[str, str]]:
    """Return models from the configured endpoint, or the retrieval-only placeholder."""
    settings = get_llm_settings()
    provider = get_provider(settings=settings)
    return provider.list_models()


def llm_status() -> dict[str, Any]:
    """Summarize the active LLM configuration for UI and health checks."""
    settings = get_llm_settings()
    return {
        "enabled": settings.enabled,
        "mode": "llm" if settings.enabled else "retrieval_only",
        "base_url": settings.base_url,
        "model": settings.model if settings.enabled else "retrieval-only",
        "reason": settings.reason,
    }
