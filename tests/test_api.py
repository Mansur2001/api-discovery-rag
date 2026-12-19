"""Tests for FastAPI discovery endpoints."""

from fastapi.testclient import TestClient

from api import app


def test_health_categories_and_search(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["indexed_apis"] == 4
        assert body["llm"]["mode"] == "retrieval_only"

        categories = client.get("/categories")
        assert categories.status_code == 200
        assert "Weather" in categories.json()["categories"]

        search = client.post(
            "/search",
            json={"query": "weather forecast", "top_k": 3, "include_explanations": True},
        )
        assert search.status_code == 200
        payload = search.json()
        assert payload["baseline_results"][0]["api_id"] == "weather_now"
        assert payload["qos_results"]
        assert "Retrieval-only mode" in payload["baseline_explanation"]

        recommend = client.post("/recommend", json={"query": "send sms", "top_k": 3})
        assert recommend.status_code == 200
        assert recommend.json()["baseline_results"][0]["api_id"] == "sms_send"

        record = client.get("/apis/pay_charge")
        assert record.status_code == 200
        assert record.json()["qos"]["rt_ms"] == 12.0

        missing = client.get("/apis/does-not-exist")
        assert missing.status_code == 404


def test_search_get_and_models(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service
        response = client.get("/search", params={"query": "image recognition", "top_k": 3})
        assert response.status_code == 200
        assert response.json()["baseline_results"][0]["api_id"] == "vision_detect"

        models = client.get("/models")
        assert models.status_code == 200
        assert models.json()["models"][0]["model_id"] == "retrieval-only"


def test_search_rejects_short_top_k(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service
        response = client.post("/search", json={"query": "weather", "top_k": 1})
        assert response.status_code == 422
