"""End-to-end retrieval-augmented question answering orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from uuid import UUID

from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.repositories.qa_logs import QALogRepository
from app.services.embeddings import EmbeddingProvider
from app.services.generation import (
    AnswerGenerationService,
    ChatProvider,
    Citation,
)
from app.services.reranking import Reranker
from app.services.retrieval import VectorRetrievalService


@dataclass(frozen=True, slots=True)
class QAMetrics:
    """Latency, usage, and configured cost for one completed QA request."""

    embedding_ms: float
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float
    input_tokens: int | None
    output_tokens: int | None
    estimated_cost: float | None

    def as_dict(self) -> dict[str, float | int | None]:
        """Return a JSON-compatible metrics snapshot."""

        return {
            "embedding_ms": self.embedding_ms,
            "retrieval_ms": self.retrieval_ms,
            "rerank_ms": self.rerank_ms,
            "generation_ms": self.generation_ms,
            "total_ms": self.total_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost": self.estimated_cost,
        }


@dataclass(frozen=True, slots=True)
class QAQueryResult:
    """Publicly relevant output from the full QA pipeline."""

    answer: str
    citations: list[Citation]
    insufficient_context: bool
    retrieval_results: list[VectorSearchResult]
    metrics: QAMetrics
    citation_validity: float = 0.0
    citation_coverage: float = 0.0


class QAQueryService:
    """Run retrieval, optional reranking, generation, costing, and logging."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        chunk_repository: ChunkRepository,
        chat_provider: ChatProvider,
        qa_log_repository: QALogRepository,
        reranker: Reranker | None = None,
        input_cost_per_1m: float = 0.0,
        output_cost_per_1m: float = 0.0,
    ) -> None:
        if input_cost_per_1m < 0 or output_cost_per_1m < 0:
            raise ValueError("Model token prices must not be negative")
        self.embedding_provider = embedding_provider
        self.chunk_repository = chunk_repository
        self.chat_provider = chat_provider
        self.qa_log_repository = qa_log_repository
        self.reranker = reranker
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

    def query(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        question: str,
        candidate_k: int = 20,
        final_k: int = 5,
        use_rerank: bool = False,
        chunk_size: int | None = None,
    ) -> QAQueryResult:
        """Execute and persist one complete grounded-answer request."""

        normalized_question = question.strip()
        if not normalized_question:
            raise ValueError("question must not be blank")

        total_started_at = perf_counter()
        retrieval_service = VectorRetrievalService(
            self.embedding_provider,
            self.chunk_repository,
            self.reranker if use_rerank else None,
        )
        retrieved = retrieval_service.retrieve(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            query=normalized_question,
            candidate_k=candidate_k,
            final_k=final_k,
            rerank=use_rerank,
            chunk_size=chunk_size,
        )

        generation_started_at = perf_counter()
        generation = AnswerGenerationService(
            self.chat_provider
        ).generate_with_usage(
            question=normalized_question,
            retrieved_chunks=retrieved,
        )
        generation_ms = (perf_counter() - generation_started_at) * 1000
        estimated_cost = _estimate_cost(
            generation.usage.input_tokens,
            generation.usage.output_tokens,
            input_cost_per_1m=self.input_cost_per_1m,
            output_cost_per_1m=self.output_cost_per_1m,
        )
        metrics = QAMetrics(
            embedding_ms=retrieval_service.embedding_ms or 0.0,
            retrieval_ms=retrieval_service.retrieval_ms or 0.0,
            rerank_ms=retrieval_service.rerank_ms or 0.0,
            generation_ms=generation_ms,
            total_ms=(perf_counter() - total_started_at) * 1000,
            input_tokens=generation.usage.input_tokens,
            output_tokens=generation.usage.output_tokens,
            estimated_cost=estimated_cost,
        )
        citations = [
            citation.model_dump(mode="json")
            for citation in generation.answer.citations
        ]
        self.qa_log_repository.create(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            question=normalized_question,
            answer=generation.answer.answer,
            citations=citations,
            metrics=metrics.as_dict(),
        )
        return QAQueryResult(
            answer=generation.answer.answer,
            citations=generation.answer.citations,
            insufficient_context=generation.answer.insufficient_context,
            retrieval_results=retrieved,
            metrics=metrics,
            citation_validity=generation.answer.citation_validity,
            citation_coverage=generation.answer.citation_coverage,
        )


def _estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    *,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float | None:
    """Calculate configured model cost only when both token counts are known."""

    if input_tokens is None or output_tokens is None:
        return None
    return (
        input_tokens * input_cost_per_1m
        + output_tokens * output_cost_per_1m
    ) / 1_000_000


__all__ = ["QAMetrics", "QAQueryResult", "QAQueryService"]
