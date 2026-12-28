"""Two ranking strategies: baseline (retrieval score) and QoS-aware (TOPSIS)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from data_loader import APIRecord
from retrieval import RetrievalResult


@dataclass
class BaselineRankedResult:
    rank: int
    api_id: str
    name: str
    category: str
    method: str
    url: str
    description: str
    similarity_score: float


@dataclass
class QoSRankedResult:
    rank: int
    api_id: str
    name: str
    category: str
    method: str
    url: str
    description: str
    similarity_score: float
    topsis_score: float
    rt_ms: float | None
    tp_rps: float | None
    availability: float | None
    valid_qos: bool


def rank_baseline(
    retrieval_results: list[RetrievalResult],
    no_qos_map: dict[str, APIRecord],
) -> list[BaselineRankedResult]:
    """Rank by retrieval similarity only (preserves retrieval order)."""
    ranked = []
    rank = 1
    for rr in retrieval_results:
        rec = no_qos_map.get(rr.api_id)
        if rec is None:
            continue
        ranked.append(
            BaselineRankedResult(
                rank=rank,
                api_id=rr.api_id,
                name=rec.name,
                category=rec.category,
                method=rec.method,
                url=rec.url,
                description=rec.description.strip() or "(No description available)",
                similarity_score=round(rr.similarity_score, 4),
            )
        )
        rank += 1
    return ranked


def rank_qos_aware(
    retrieval_results: list[RetrievalResult],
    qos_map: dict[str, APIRecord],
    weights: dict[str, float],
    cost_criteria: set[str],
) -> list[QoSRankedResult]:
    """Re-rank using TOPSIS on QoS metrics + similarity."""
    if not retrieval_results:
        return []

    pairs = []
    for rr in retrieval_results:
        rec = qos_map.get(rr.api_id)
        if rec is None:
            continue
        pairs.append((rr, rec))

    if not pairs:
        return []

    criteria_data = _impute_qos_values(pairs)
    criteria_names = ["rt_ms", "tp_rps", "availability", "similarity"]
    matrix = [
        [row["rt_ms"], row["tp_rps"], row["availability"], row["similarity"]]
        for row in criteria_data
    ]
    weight_values = [weights[name] for name in criteria_names]
    is_cost = [name in cost_criteria for name in criteria_names]
    scores = _topsis_score(matrix, weight_values, is_cost)

    indexed = list(zip(pairs, criteria_data, scores))
    indexed.sort(key=lambda item: item[2], reverse=True)

    ranked = []
    for rank, ((rr, rec), _cd, score) in enumerate(indexed, 1):
        qos = rec.qos
        ranked.append(
            QoSRankedResult(
                rank=rank,
                api_id=rr.api_id,
                name=rec.name,
                category=rec.category,
                method=rec.method,
                url=rec.url,
                description=rec.description.strip() or "(No description available)",
                similarity_score=round(rr.similarity_score, 4),
                topsis_score=round(float(score), 4),
                rt_ms=qos.rt_ms if qos else None,
                tp_rps=qos.tp_rps if qos else None,
                availability=qos.availability if qos else None,
                valid_qos=qos.valid_qos if qos else False,
            )
        )
    return ranked


def _topsis_score(
    decision_matrix: list[list[float]],
    weights: list[float],
    is_cost: list[bool],
) -> list[float]:
    """Compute TOPSIS scores for a decision matrix.

    Steps:
    1. Normalize columns by L2 norm
    2. Apply weights
    3. Find ideal best (A+) and ideal worst (A-)
    4. Compute Euclidean distances to A+ and A-
    5. Score = D- / (D+ + D-)
    """
    n_rows = len(decision_matrix)
    if n_rows == 0:
        return []
    n_cols = len(decision_matrix[0])
    if n_rows == 1:
        return [1.0]

    norms = []
    for col in range(n_cols):
        norm = math.sqrt(sum(decision_matrix[row][col] ** 2 for row in range(n_rows)))
        norms.append(norm if norm else 1.0)

    weighted = [
        [(decision_matrix[row][col] / norms[col]) * weights[col] for col in range(n_cols)]
        for row in range(n_rows)
    ]

    ideal_best = []
    ideal_worst = []
    for col in range(n_cols):
        values = [weighted[row][col] for row in range(n_rows)]
        if is_cost[col]:
            ideal_best.append(min(values))
            ideal_worst.append(max(values))
        else:
            ideal_best.append(max(values))
            ideal_worst.append(min(values))

    scores = []
    for row in range(n_rows):
        d_plus = math.sqrt(
            sum((weighted[row][col] - ideal_best[col]) ** 2 for col in range(n_cols))
        )
        d_minus = math.sqrt(
            sum((weighted[row][col] - ideal_worst[col]) ** 2 for col in range(n_cols))
        )
        denominator = d_plus + d_minus
        scores.append(d_minus / denominator if denominator > 0 else 0.5)
    return scores


def _impute_qos_values(
    pairs: list[tuple[RetrievalResult, APIRecord]],
) -> list[dict]:
    """Impute null/missing QoS values with worst-in-column defaults."""
    valid_rt = [
        pair[1].qos.rt_ms
        for pair in pairs
        if pair[1].qos and pair[1].qos.rt_ms is not None
    ]
    valid_tp = [
        pair[1].qos.tp_rps
        for pair in pairs
        if pair[1].qos and pair[1].qos.tp_rps is not None
    ]

    default_rt = max(valid_rt) if valid_rt else 100.0
    default_tp = min(valid_tp) if valid_tp else 0.001

    results = []
    for rr, rec in pairs:
        qos = rec.qos
        if qos is None:
            results.append(
                {
                    "rt_ms": default_rt,
                    "tp_rps": default_tp,
                    "availability": 0.0,
                    "similarity": rr.similarity_score,
                }
            )
        else:
            results.append(
                {
                    "rt_ms": qos.rt_ms if qos.rt_ms is not None else default_rt,
                    "tp_rps": qos.tp_rps if qos.tp_rps is not None else default_tp,
                    "availability": qos.availability if qos.availability is not None else 0.0,
                    "similarity": rr.similarity_score,
                }
            )
    return results
