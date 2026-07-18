"""Cross-encoder scoring for second-stage retrieval ranking."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
import math
from typing import Any, Protocol

from app.config import settings


class Reranker(Protocol):
    """Interface used by retrieval without coupling tests to a model."""

    def score_batch(self, query: str, chunks: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    """Score query/chunk pairs in one CrossEncoder prediction batch."""

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("RERANK_MODEL must be configured")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if model_factory is None:
            from sentence_transformers import CrossEncoder

            model_factory = CrossEncoder

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model_factory(model_name)

    def score_batch(self, query: str, chunks: Sequence[str]) -> list[float]:
        """Return one finite relevance score for every candidate chunk."""

        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be blank")

        candidate_texts = list(chunks)
        if not candidate_texts:
            return []
        if any(not isinstance(chunk, str) for chunk in candidate_texts):
            raise TypeError("All rerank candidates must be strings")

        pairs = [[normalized_query, chunk] for chunk in candidate_texts]
        raw_scores = self._model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        values = raw_scores.tolist() if hasattr(raw_scores, "tolist") else raw_scores
        scores = [float(value) for value in values]
        validate_rerank_scores(scores, expected_count=len(candidate_texts))
        return scores


def validate_rerank_scores(
    scores: Sequence[float], *, expected_count: int
) -> None:
    """Reject missing, extra, or non-finite CrossEncoder scores."""

    if len(scores) != expected_count:
        raise ValueError(
            f"Reranker returned {len(scores)} scores for {expected_count} chunks"
        )
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("Reranker returned a non-finite score")


@lru_cache(maxsize=4)
def get_reranker(model_name: str | None = None) -> Reranker:
    """Return a process-wide reranker using ``RERANK_MODEL`` by default."""

    selected_model = settings.rerank_model if model_name is None else model_name
    return CrossEncoderReranker(selected_model)


__all__ = [
    "CrossEncoderReranker",
    "Reranker",
    "get_reranker",
    "validate_rerank_scores",
]
