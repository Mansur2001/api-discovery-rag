"""Tests for the default BM25 retriever."""

from retrieval import BM25Index, tokenize


def test_tokenize_lowercases_and_splits():
    assert tokenize("Weather Forecast!") == ["weather", "forecast"]


def test_bm25_returns_relevant_api(bm25_index):
    results = bm25_index.query("weather forecast", top_k=3)
    assert results
    assert results[0].api_id == "weather_now"
    assert results[0].similarity_score == 1.0


def test_bm25_category_filter(bm25_index):
    results = bm25_index.query("payment", top_k=3, category_filter="Payments")
    assert results
    assert all(item.api_id == "pay_charge" for item in results)


def test_bm25_empty_query(bm25_index):
    assert bm25_index.query("   ", top_k=3) == []


def test_bm25_unknown_query_returns_empty(sample_records):
    index = BM25Index(sample_records[0])
    assert index.query("zzzznotfound", top_k=3) == []
