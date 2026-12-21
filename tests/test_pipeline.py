"""Tests for the shared discovery pipeline."""

from pipeline import serialize_search_result


def test_pipeline_search_retrieval_only(discovery_service):
    result = discovery_service.search("payment processing", top_k=3, include_explanations=True)
    assert result["llm_enabled"] is False
    assert result["model_id"] == "retrieval-only"
    assert result["baseline_results"][0].api_id == "pay_charge"
    assert "Retrieval-only mode" in result["baseline_explanation"]

    serialized = serialize_search_result(result)
    assert serialized["baseline_results"][0]["name"] == "Charge Card"


def test_pipeline_health(discovery_service):
    health = discovery_service.health()
    assert health["dataset_size"] == 4
    assert health["indexed_apis"] == 4
    assert health["retrieval_backend"] == "bm25"


def test_pipeline_uses_mocked_llm(discovery_service, monkeypatch):
    class FakeProvider:
        model_id = "fake-model"

        def is_available(self):
            return True, ""

        def generate(self, prompt, max_tokens=1024, temperature=0.3):
            return "Mocked explanation for the ranked APIs."

    monkeypatch.setattr("pipeline.get_provider", lambda model=None: FakeProvider())
    result = discovery_service.search("weather forecast", top_k=3, include_explanations=True)
    assert result["llm_enabled"] is True
    assert result["model_id"] == "fake-model"
    assert result["baseline_explanation"] == "Mocked explanation for the ranked APIs."
    assert result["qos_explanation"] == "Mocked explanation for the ranked APIs."
