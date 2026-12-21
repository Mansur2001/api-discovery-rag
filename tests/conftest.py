"""Shared fixtures for API discovery tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

os.environ.setdefault("LLM_MODE", "off")
os.environ.setdefault("DISCOVERY_SKIP_STARTUP", "1")
os.environ.setdefault("RETRIEVAL_BACKEND", "bm25")

from data_loader import parse_records
from pipeline import DiscoveryService
from retrieval import BM25Index

NO_QOS_RAW = [
    {
        "api_id": "weather_now",
        "category": "Weather",
        "name": "Weather Now",
        "description": "Current weather forecast for a city",
        "method": "GET",
        "url": "https://example.test/weather",
        "_file": "weather.json",
        "_tool": "weather",
    },
    {
        "api_id": "pay_charge",
        "category": "Payments",
        "name": "Charge Card",
        "description": "Create a payment charge",
        "method": "POST",
        "url": "https://example.test/pay",
        "_file": "pay.json",
        "_tool": "pay",
    },
    {
        "api_id": "sms_send",
        "category": "Messaging",
        "name": "Send SMS",
        "description": "Send SMS messages to a phone number",
        "method": "POST",
        "url": "https://example.test/sms",
        "_file": "sms.json",
        "_tool": "sms",
    },
    {
        "api_id": "vision_detect",
        "category": "Vision",
        "name": "Image Recognition",
        "description": "Image recognition and object labels",
        "method": "POST",
        "url": "https://example.test/vision",
        "_file": "vision.json",
        "_tool": "vision",
    },
]

WITH_QOS_RAW = [
    {**NO_QOS_RAW[0], "qos": {"rt_ms": 40.0, "tp_rps": 20.0, "availability": 0.99, "valid_qos": True}},
    {**NO_QOS_RAW[1], "qos": {"rt_ms": 12.0, "tp_rps": 80.0, "availability": 0.995, "valid_qos": True}},
    {**NO_QOS_RAW[2], "qos": {"rt_ms": None, "tp_rps": 15.0, "availability": 0.97, "valid_qos": False}},
    {**NO_QOS_RAW[3], "qos": {"rt_ms": 90.0, "tp_rps": None, "availability": 0.96, "valid_qos": False}},
]


@pytest.fixture
def sample_records():
    no_qos = parse_records(NO_QOS_RAW, has_qos=False)
    with_qos = parse_records(WITH_QOS_RAW, has_qos=True)
    return no_qos, with_qos


@pytest.fixture
def bm25_index(sample_records):
    return BM25Index(sample_records[0])


@pytest.fixture
def discovery_service(bm25_index, sample_records):
    no_qos, with_qos = sample_records
    return DiscoveryService(
        retriever=bm25_index,
        auto_index=False,
        no_qos_records=no_qos,
        with_qos_records=with_qos,
        backend="bm25",
    )


@pytest.fixture
def vector_store(tmp_path: Path, sample_records):
    pytest.importorskip("chromadb")
    from chromadb.api.types import Documents, EmbeddingFunction, Embeddings

    from vector_store import VectorStore

    keywords = ["weather", "forecast", "payment", "sms", "image", "recognition"]

    class KeywordEmbeddingFunction(EmbeddingFunction):
        def __init__(self) -> None:
            pass

        def get_config(self) -> dict:
            return {"keywords": keywords}

        @staticmethod
        def build_from_config(config: dict) -> KeywordEmbeddingFunction:
            return KeywordEmbeddingFunction()

        def __call__(self, input: Documents) -> Embeddings:
            vectors = []
            for text in input:
                lowered = text.lower()
                vec = [1.0 if keyword in lowered else 0.0 for keyword in keywords]
                if sum(vec) == 0:
                    vec[0] = 0.01
                vectors.append(vec)
            return vectors

        @staticmethod
        def name() -> str:
            return "keyword-test-ef"

    store = VectorStore(
        persist_dir=str(tmp_path / "chroma"),
        embedding_function=KeywordEmbeddingFunction(),
        collection_name="test_api_discovery",
    )
    store.build_index(sample_records[0])
    return store


def pytest_configure(config):
    config.addinivalue_line("markers", "chroma: tests that need the optional Chroma stack")
