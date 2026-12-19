"""Tests for ChromaDB indexing and retrieval."""

from vector_store import VectorStore
from tests.conftest import KeywordEmbeddingFunction


def test_index_and_query_returns_relevant_api(vector_store):
    results = vector_store.query("weather forecast", top_k=3)
    assert results
    assert results[0].api_id == "weather_now"
    assert results[0].similarity_score > 0


def test_category_filter(vector_store):
    results = vector_store.query("payment", top_k=3, category_filter="Payments")
    assert results
    assert all(item.api_id == "pay_charge" for item in results)


def test_empty_query_returns_no_results(vector_store):
    assert vector_store.query("   ", top_k=3) == []


def test_reset_clears_index(vector_store, sample_records):
    assert vector_store.count() == 4
    vector_store.reset()
    assert vector_store.count() == 0
    vector_store.build_index(sample_records[0])
    assert vector_store.is_complete(4)


def test_query_clamps_top_k_to_collection_size(tmp_path, sample_records):
    store = VectorStore(
        persist_dir=str(tmp_path / "chroma2"),
        embedding_function=KeywordEmbeddingFunction(),
        collection_name="clamp_collection",
    )
    store.build_index(sample_records[0][:2])
    results = store.query("sms", top_k=10)
    assert len(results) == 2
