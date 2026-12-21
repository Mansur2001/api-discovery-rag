"""Tests for baseline ranking and TOPSIS QoS ranking."""

from config import TOPSIS_COST_CRITERIA, TOPSIS_WEIGHTS
from ranker import _topsis_score, rank_baseline, rank_qos_aware
from retrieval import RetrievalResult


def test_rank_baseline_preserves_similarity_order(sample_records):
    no_qos, _ = sample_records
    no_qos_map = {record.api_id: record for record in no_qos}
    retrieval = [
        RetrievalResult(api_id="sms_send", similarity_score=0.91),
        RetrievalResult(api_id="weather_now", similarity_score=0.72),
        RetrievalResult(api_id="missing", similarity_score=0.50),
    ]
    ranked = rank_baseline(retrieval, no_qos_map)
    assert [item.api_id for item in ranked] == ["sms_send", "weather_now"]
    assert [item.rank for item in ranked] == [1, 2]


def test_rank_qos_aware_prefers_better_qos_when_similarity_is_close(sample_records):
    _, with_qos = sample_records
    qos_map = {record.api_id: record for record in with_qos}
    retrieval = [
        RetrievalResult(api_id="weather_now", similarity_score=0.80),
        RetrievalResult(api_id="pay_charge", similarity_score=0.79),
    ]
    ranked = rank_qos_aware(retrieval, qos_map, TOPSIS_WEIGHTS, TOPSIS_COST_CRITERIA)
    assert ranked[0].api_id == "pay_charge"
    assert ranked[0].topsis_score >= ranked[1].topsis_score


def test_rank_qos_imputes_missing_metrics(sample_records):
    _, with_qos = sample_records
    qos_map = {record.api_id: record for record in with_qos}
    retrieval = [
        RetrievalResult(api_id="sms_send", similarity_score=0.7),
        RetrievalResult(api_id="vision_detect", similarity_score=0.6),
    ]
    ranked = rank_qos_aware(retrieval, qos_map, TOPSIS_WEIGHTS, TOPSIS_COST_CRITERIA)
    assert len(ranked) == 2
    assert ranked[0].rank == 1


def test_topsis_single_row_scores_one():
    scores = _topsis_score([[10.0, 5.0, 0.9, 0.8]], [0.25, 0.25, 0.30, 0.20], [True, False, False, False])
    assert scores == [1.0]


def test_topsis_cost_criterion_prefers_lower_latency():
    matrix = [
        [10.0, 10.0, 0.9, 0.8],
        [90.0, 10.0, 0.9, 0.8],
    ]
    scores = _topsis_score(matrix, [0.25, 0.25, 0.30, 0.20], [True, False, False, False])
    assert scores[0] > scores[1]


def test_empty_retrieval_returns_empty_rankings(sample_records):
    no_qos, with_qos = sample_records
    assert rank_baseline([], {r.api_id: r for r in no_qos}) == []
    assert rank_qos_aware([], {r.api_id: r for r in with_qos}, TOPSIS_WEIGHTS, TOPSIS_COST_CRITERIA) == []
