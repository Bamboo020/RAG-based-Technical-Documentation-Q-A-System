"""Embedding-backed, ownership-scoped vector retrieval."""

from __future__ import annotations

from dataclasses import replace
import logging
from time import perf_counter
from uuid import UUID

from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.services.embeddings import EmbeddingProvider, validate_vectors
from app.services.reranking import Reranker, validate_rerank_scores


logger = logging.getLogger(__name__)


class VectorRetrievalService:
    """Embed a query and retrieve its nearest chunks from pgvector."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        repository: ChunkRepository,
        reranker: Reranker | None = None,
    ) -> None:
        if provider.dimension != repository.embedding_dimension:
            raise ValueError(
                "Embedding provider and chunk repository dimensions must match"
            )
        self.provider = provider
        self.repository = repository
        self.reranker = reranker
        self.embedding_ms: float | None = None
        self.retrieval_ms: float | None = None
        self.rerank_ms: float | None = None

    def retrieve(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        query: str,
        candidate_k: int = 20,
        final_k: int = 5,
        rerank: bool = False,
        chunk_size: int | None = None,
    ) -> list[VectorSearchResult]:
        """Return the final vector-ranked or cross-encoder-ranked candidates."""

        normalized_query = query.strip()
        if not normalized_query:
            raise ValueError("query must not be blank")
        if not 1 <= candidate_k <= 100:
            raise ValueError("candidate_k must be between 1 and 100")
        if not 1 <= final_k <= 100:
            raise ValueError("final_k must be between 1 and 100")
        if final_k > candidate_k:
            raise ValueError("final_k must not exceed candidate_k")
        if rerank and self.reranker is None:
            raise ValueError("A reranker is required when rerank is enabled")

        self.embedding_ms = None
        self.retrieval_ms = None
        self.rerank_ms = None

        started_at = perf_counter()
        vectors = self.provider.embed_batch([normalized_query])
        validate_vectors(
            vectors,
            expected_count=1,
            expected_dimension=self.provider.dimension,
        )
        self.embedding_ms = (perf_counter() - started_at) * 1000

        started_at = perf_counter()
        search_arguments = {
            "user_id": user_id,
            "knowledge_base_id": knowledge_base_id,
            "query_embedding": vectors[0],
            "candidate_k": candidate_k,
        }
        if chunk_size is not None:
            search_arguments["chunk_size"] = chunk_size
        candidates = self.repository.search_similar(**search_arguments)
        self.retrieval_ms = (perf_counter() - started_at) * 1000
        if not rerank:
            return candidates[:final_k]

        started_at = perf_counter()
        scores = self.reranker.score_batch(  # type: ignore[union-attr]
            normalized_query,
            [candidate.content for candidate in candidates],
        )
        validate_rerank_scores(scores, expected_count=len(candidates))
        reranked = sorted(
            (
                replace(candidate, rerank_score=score)
                for candidate, score in zip(candidates, scores, strict=True)
            ),
            key=lambda candidate: candidate.rerank_score,  # type: ignore[arg-type,return-value]
            reverse=True,
        )
        self.rerank_ms = (perf_counter() - started_at) * 1000
        logger.info(
            "Reranked retrieval candidates",
            extra={
                "rerank_ms": self.rerank_ms,
                "candidate_count": len(candidates),
            },
        )
        return reranked[:final_k]


__all__ = ["VectorRetrievalService"]
