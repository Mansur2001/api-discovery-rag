"""Tests for FastAPI discovery endpoints and dashboard."""

from fastapi.testclient import TestClient

from api import app


def test_dashboard_health_categories_and_search(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service

        dashboard = client.get("/")
        assert dashboard.status_code == 200
        assert "API Discovery Dashboard" in dashboard.text
        assert "Search for APIs" in dashboard.text
        assert "/static/app.js" in dashboard.text

        css = client.get("/static/styles.css")
        js = client.get("/static/app.js")
        assert css.status_code == 200
        assert js.status_code == 200

        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["indexed_apis"] == 4
        assert body["retrieval_backend"] == "bm25"
        assert body["llm"]["mode"] == "retrieval_only"

        categories = client.get("/categories")
        assert categories.status_code == 200
        assert "Weather" in categories.json()["categories"]

        backends = client.get("/backends")
        assert backends.status_code == 200
        assert "bm25" in backends.json()["backends"]

        search = client.post(
            "/search",
            json={"query": "weather forecast", "top_k": 3, "include_explanations": True},
        )
        assert search.status_code == 200
        payload = search.json()
        assert payload["baseline_results"][0]["api_id"] == "weather_now"
        assert payload["qos_results"]
        assert payload["retrieval_backend"] == "bm25"
        assert "Retrieval-only mode" in payload["baseline_explanation"]

        recommend = client.post("/recommend", json={"query": "send sms", "top_k": 3})
        assert recommend.status_code == 200
        assert recommend.json()["baseline_results"][0]["api_id"] == "sms_send"

        record = client.get("/apis/pay_charge")
        assert record.status_code == 200
        assert record.json()["qos"]["rt_ms"] == 12.0

        missing = client.get("/apis/does-not-exist")
        assert missing.status_code == 404


def test_search_get_models_and_pagination_window(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service
        response = client.get("/search", params={"query": "image recognition", "top_k": 3})
        assert response.status_code == 200
        payload = response.json()
        assert payload["baseline_results"][0]["api_id"] == "vision_detect"
        assert len(payload["baseline_results"]) <= 3

        models = client.get("/models")
        assert models.status_code == 200
        assert models.json()["models"][0]["model_id"] == "retrieval-only"


def test_search_rejects_short_top_k(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service
        response = client.post("/search", json={"query": "weather", "top_k": 1})
        assert response.status_code == 422


def test_search_empty_query_rejected(discovery_service):
    with TestClient(app) as client:
        app.state.service = discovery_service
        response = client.post("/search", json={"query": "", "top_k": 3})
        assert response.status_code == 422
