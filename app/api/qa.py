"""Complete retrieval-augmented question-answer API."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.api.dependencies import CurrentUser, DatabaseSession
from app.config import settings
from app.repositories.chunks import ChunkRepository
from app.repositories.knowledge_bases import get_owned_knowledge_base
from app.repositories.qa_logs import QALogRepository
from app.schemas import (
    QAMetricsResponse,
    QAQueryRequest,
    QAQueryResponse,
    RetrievalResultResponse,
)
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.generation import ChatProvider, get_chat_provider
from app.services.qa import QAQueryService
from app.services.reranking import Reranker, get_reranker


router = APIRouter(prefix="/api/qa", tags=["qa"])


def get_qa_embedding_provider(request: Request) -> EmbeddingProvider:
    """Use the startup-loaded embedding provider or the configured fallback."""

    provider = getattr(request.app.state, "embedding_provider", None)
    return provider if provider is not None else get_embedding_provider()


def get_qa_chat_provider(request: Request) -> ChatProvider:
    """Use an injected chat provider or lazily construct the configured client."""

    provider = getattr(request.app.state, "chat_provider", None)
    return provider if provider is not None else get_chat_provider()


def get_qa_reranker(request: Request) -> Reranker:
    """Use an injected reranker or lazily load the configured CrossEncoder."""

    reranker = getattr(request.app.state, "reranker", None)
    return reranker if reranker is not None else get_reranker()


QAEmbeddingProvider = Annotated[
    EmbeddingProvider,
    Depends(get_qa_embedding_provider),
]
QAChatProvider = Annotated[ChatProvider, Depends(get_qa_chat_provider)]


@router.post("/query", response_model=QAQueryResponse)
def query(
    payload: QAQueryRequest,
    request: Request,
    db: DatabaseSession,
    current_user: CurrentUser,
    embedding_provider: QAEmbeddingProvider,
    chat_provider: QAChatProvider,
) -> QAQueryResponse:
    """Answer a question only from the selected user-owned knowledge base."""

    if (
        get_owned_knowledge_base(
            db,
            payload.knowledge_base_id,
            current_user.id,
        )
        is None
    ):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found",
        )

    service = QAQueryService(
        embedding_provider=embedding_provider,
        chunk_repository=ChunkRepository(
            db,
            embedding_dimension=embedding_provider.dimension,
        ),
        chat_provider=chat_provider,
        qa_log_repository=QALogRepository(db),
        reranker=get_qa_reranker(request) if payload.use_rerank else None,
        input_cost_per_1m=settings.model_input_cost_per_1m,
        output_cost_per_1m=settings.model_output_cost_per_1m,
    )
    result = service.query(
        user_id=current_user.id,
        knowledge_base_id=payload.knowledge_base_id,
        question=payload.question,
        candidate_k=payload.candidate_k,
        final_k=payload.final_k,
        use_rerank=payload.use_rerank,
    )
    return QAQueryResponse(
        answer=result.answer,
        citations=[citation.model_dump(mode="json") for citation in result.citations],
        insufficient_context=result.insufficient_context,
        retrieval_results=[
            RetrievalResultResponse.model_validate(item)
            for item in result.retrieval_results
        ],
        metrics=QAMetricsResponse.model_validate(result.metrics.as_dict()),
    )


__all__ = [
    "get_qa_chat_provider",
    "get_qa_embedding_provider",
    "get_qa_reranker",
    "router",
]
