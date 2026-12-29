"""Tests for LLM configuration and the OpenAI-compatible provider."""

import httpx
import pytest

from config import get_llm_settings, normalize_base_url
from llm_provider import (
    LLMAuthError,
    LLMError,
    OpenAICompatibleProvider,
    RetrievalOnlyProvider,
    fetch_available_models,
    get_provider,
)


def test_normalize_base_url_appends_v1():
    assert normalize_base_url("http://localhost:11434") == "http://localhost:11434/v1"
    assert normalize_base_url("http://localhost:8080/v1/") == "http://localhost:8080/v1"


def test_normalize_azure_base_url_uses_openai_v1():
    assert (
        normalize_base_url("https://demo.openai.azure.com")
        == "https://demo.openai.azure.com/openai/v1"
    )
    assert (
        normalize_base_url("https://demo.openai.azure.com/openai/v1/")
        == "https://demo.openai.azure.com/openai/v1"
    )


def test_auto_mode_without_credentials_is_retrieval_only(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_AI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_AI_KEY", raising=False)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    settings = get_llm_settings()
    assert settings.enabled is False
    provider = get_provider(settings=settings)
    assert isinstance(provider, RetrievalOnlyProvider)


def test_local_base_url_enables_provider_without_real_key(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("LLM_MODEL", "llama3.2")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    settings = get_llm_settings()
    assert settings.enabled is True
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.api_key == "not-needed"
    assert settings.model == "llama3.2"


def test_ai_gateway_key_uses_vercel_gateway(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "gateway-test-key")
    settings = get_llm_settings()
    assert settings.enabled is True
    assert settings.base_url == "https://ai-gateway.vercel.sh/v1"
    assert settings.api_key == "gateway-test-key"
    assert settings.model == "openai/gpt-4o-mini"
    assert "Vercel AI Gateway" in settings.reason


def test_azure_endpoint_and_key_enable_azure_provider(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "azure-test-key")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    settings = get_llm_settings()
    assert settings.enabled is True
    assert settings.base_url == "https://demo.openai.azure.com/openai/v1"
    assert settings.api_key == "azure-test-key"
    assert settings.model == "gpt-4o-mini"
    assert "Azure OpenAI" in settings.reason


def test_azure_endpoint_without_key_stays_retrieval_only(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://demo.openai.azure.com")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_AI_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = get_llm_settings()
    assert settings.enabled is False
    assert "AZURE_OPENAI_API_KEY" in settings.reason


def test_azure_provider_sends_api_key_header():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["api_key"] = request.headers.get("api-key")
        seen["authorization"] = request.headers.get("authorization")
        seen["path"] = request.url.path
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Azure explanation"}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        model_id="gpt-4o-mini",
        base_url="https://demo.openai.azure.com/openai/v1",
        api_key="azure-test-key",
        client=client,
    )
    assert provider.generate("explain") == "Azure explanation"
    assert seen["api_key"] == "azure-test-key"
    assert seen["authorization"] == "Bearer azure-test-key"
    assert seen["path"].endswith("/chat/completions")


def test_openai_key_uses_cloud_default(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "auto")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    settings = get_llm_settings()
    assert settings.enabled is True
    assert settings.base_url == "https://api.openai.com/v1"
    assert settings.api_key == "sk-test"


def test_llm_mode_off_ignores_credentials(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "off")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    settings = get_llm_settings()
    assert settings.enabled is False


def test_generate_parses_chat_completion():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "  Weather Now is the best match.  "}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        model_id="llama3.2",
        base_url="http://llm.test/v1",
        api_key="not-needed",
        client=client,
    )
    assert provider.generate("explain") == "Weather Now is the best match."


def test_generate_joins_multipart_content():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": [{"text": "Hello "}, {"text": "world"}]}}]},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        model_id="local",
        base_url="http://llm.test/v1",
        api_key="x",
        client=client,
    )
    assert provider.generate("prompt") == "Hello world"


def test_generate_maps_auth_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        model_id="gpt-4o-mini",
        base_url="http://llm.test/v1",
        api_key="bad",
        client=client,
    )
    with pytest.raises(LLMAuthError):
        provider.generate("prompt")


def test_list_models_falls_back_to_configured_model():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="nope")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    provider = OpenAICompatibleProvider(
        model_id="qwen2.5",
        base_url="http://llm.test/v1",
        api_key="x",
        client=client,
    )
    assert provider.list_models() == [{"model_id": "qwen2.5", "display_name": "qwen2.5"}]


def test_retrieval_only_generate_raises():
    provider = RetrievalOnlyProvider()
    with pytest.raises(LLMError, match="Retrieval-only"):
        provider.generate("prompt")


def test_fetch_available_models_in_off_mode(monkeypatch):
    monkeypatch.setenv("LLM_MODE", "off")
    models = fetch_available_models()
    assert models[0]["model_id"] == "retrieval-only"
