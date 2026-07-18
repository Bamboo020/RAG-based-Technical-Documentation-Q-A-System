"""Ownership-isolated vector retrieval route."""

from __future__ import annotations

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status

from app.api.dependencies import CurrentUser, DatabaseSession
from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.repositories.knowledge_bases import get_owned_knowledge_base
from app.schemas import RetrievalRequest, RetrievalResultResponse
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.reranking import Reranker, get_reranker
from app.services.retrieval import VectorRetrievalService


router = APIRouter(prefix="/api/knowledge-bases", tags=["retrieval"])


def get_retrieval_embedding_provider(request: Request) -> EmbeddingProvider:
    """Use the startup-loaded provider, with a lazy fallback for tests."""

    provider = getattr(request.app.state, "embedding_provider", None)
    return provider if provider is not None else get_embedding_provider()


RetrievalEmbeddingProvider = Annotated[
    EmbeddingProvider,
    Depends(get_retrieval_embedding_provider),
]


def get_retrieval_reranker(request: Request) -> Reranker:
    """Use an injected reranker or lazily load the configured CrossEncoder."""

    reranker = getattr(request.app.state, "reranker", None)
    return reranker if reranker is not None else get_reranker()


@router.post(
    "/{knowledge_base_id}/retrieve",
    response_model=list[RetrievalResultResponse],
    response_model_exclude_unset=True,
)
def retrieve_chunks(
    knowledge_base_id: UUID,
    payload: RetrievalRequest,
    request: Request,
    response: Response,
    db: DatabaseSession,
    current_user: CurrentUser,
    provider: RetrievalEmbeddingProvider,
) -> list[RetrievalResultResponse]:
    """Retrieve candidates only from the authenticated user's knowledge base."""

    if get_owned_knowledge_base(db, knowledge_base_id, current_user.id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found",
        )

    repository = ChunkRepository(db, embedding_dimension=provider.dimension)
    reranker = get_retrieval_reranker(request) if payload.rerank else None
    service = VectorRetrievalService(provider, repository, reranker)
    results = service.retrieve(
        user_id=current_user.id,
        knowledge_base_id=knowledge_base_id,
        query=payload.query,
        candidate_k=payload.candidate_k,
        final_k=payload.final_k,
        rerank=payload.rerank,
    )
    if service.rerank_ms is not None:
        response.headers["X-Rerank-Ms"] = f"{service.rerank_ms:.3f}"
    return [_to_response(result) for result in results]


def _to_response(result: VectorSearchResult) -> RetrievalResultResponse:
    """Keep the T09 payload unchanged unless a rerank score exists."""

    values = {
        "chunk_id": result.chunk_id,
        "document_id": result.document_id,
        "content": result.content,
        "page_number": result.page_number,
        "heading": result.heading,
        "vector_score": result.vector_score,
    }
    if result.rerank_score is not None:
        values["rerank_score"] = result.rerank_score
    return RetrievalResultResponse.model_validate(values)


__all__ = [
    "get_retrieval_embedding_provider",
    "get_retrieval_reranker",
    "router",
]
