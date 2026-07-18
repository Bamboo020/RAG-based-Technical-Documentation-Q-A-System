"""Tests for batched CrossEncoder rerank scoring."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.services import reranking
from app.services.reranking import CrossEncoderReranker


class FakeScores:
    def __init__(self, values: list[float]) -> None:
        self.values = values

    def tolist(self) -> list[float]:
        return self.values


class FakeCrossEncoder:
    def __init__(self, scores: list[float]) -> None:
        self.scores = scores
        self.calls: list[tuple[list[list[str]], dict[str, object]]] = []

    def predict(
        self, pairs: list[list[str]], **kwargs: object
    ) -> FakeScores:
        self.calls.append((pairs, kwargs))
        return FakeScores(self.scores)


def test_cross_encoder_scores_all_query_chunk_pairs_in_one_batch() -> None:
    model = FakeCrossEncoder([0.25, 0.9])
    requested_models: list[str] = []

    def model_factory(model_name: str) -> FakeCrossEncoder:
        requested_models.append(model_name)
        return model

    provider = CrossEncoderReranker(
        "rerank-from-env",
        batch_size=16,
        model_factory=model_factory,
    )

    scores = provider.score_batch("  database migration  ", ["first", "second"])

    assert requested_models == ["rerank-from-env"]
    assert scores == [0.25, 0.9]
    assert model.calls == [
        (
            [
                ["database migration", "first"],
                ["database migration", "second"],
            ],
            {
                "batch_size": 16,
                "show_progress_bar": False,
                "convert_to_numpy": True,
            },
        )
    ]


def test_empty_rerank_batch_does_not_call_model() -> None:
    model = FakeCrossEncoder([])
    provider = CrossEncoderReranker("fake", model_factory=lambda _name: model)

    assert provider.score_batch("query", []) == []
    assert model.calls == []


@pytest.mark.parametrize("scores", [[0.1], [0.1, float("nan")]])
def test_reranker_rejects_invalid_model_scores(scores: list[float]) -> None:
    model = FakeCrossEncoder(scores)
    provider = CrossEncoderReranker("fake", model_factory=lambda _name: model)

    with pytest.raises(ValueError, match="Reranker returned"):
        provider.score_batch("query", ["first", "second"])


def test_get_reranker_uses_configured_model_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[str] = []
    sentinel = object()
    monkeypatch.setattr(
        reranking,
        "settings",
        SimpleNamespace(rerank_model="configured-reranker"),
    )
    monkeypatch.setattr(
        reranking,
        "CrossEncoderReranker",
        lambda model_name: created.append(model_name) or sentinel,
    )
    reranking.get_reranker.cache_clear()
    try:
        assert reranking.get_reranker() is sentinel
    finally:
        reranking.get_reranker.cache_clear()

    assert created == ["configured-reranker"]
