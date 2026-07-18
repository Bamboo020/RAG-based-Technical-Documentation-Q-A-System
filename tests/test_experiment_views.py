"""Tests for experiment comparison and chart-row preparation."""

import pytest

from ui.streamlit_app import build_experiment_views


def test_build_experiment_views_aggregates_requested_charts() -> None:
    results = [
        {
            "chunk_size": 256,
            "top_k": 3,
            "use_rerank": False,
            "recall_at_k": 0.6,
            "mrr": 0.5,
            "average_latency_ms": 10.0,
            "p95_latency_ms": 12.0,
            "average_cost": 0.01,
            "quality_score": 0.55,
        },
        {
            "chunk_size": 512,
            "top_k": 3,
            "use_rerank": True,
            "recall_at_k": 0.8,
            "mrr": 0.9,
            "average_latency_ms": 30.0,
            "p95_latency_ms": 35.0,
            "average_cost": None,
            "quality_score": 0.85,
        },
    ]

    views = build_experiment_views(results)

    assert len(views["comparison"]) == 2
    assert len(views["chunk_recall"]) == 2
    assert views["rerank_mrr"] == [
        {"rerank": "False", "mrr": 0.5},
        {"rerank": "True", "mrr": 0.9},
    ]
    assert views["top_k_latency"] == [
        {"top_k": 3, "latency_ms": pytest.approx(20.0)}
    ]
    assert len(views["quality_cost"]) == 1
