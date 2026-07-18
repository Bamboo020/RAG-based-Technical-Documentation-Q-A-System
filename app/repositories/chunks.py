"""Persistence operations for embedded document chunks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models import Chunk, Document


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """A chunk and its cosine-similarity score."""

    chunk_id: UUID
    document_id: UUID
    content: str
    page_number: int | None
    heading: str | None
    vector_score: float
    rerank_score: float | None = None
    document_name: str | None = None


class ChunkRepository:
    """Batch-oriented data access for document chunks."""

    def __init__(
        self,
        db: Session,
        *,
        embedding_dimension: int | None = None,
    ) -> None:
        self.db = db
        self.embedding_dimension = (
            settings.embedding_dimension
            if embedding_dimension is None
            else embedding_dimension
        )
        if self.embedding_dimension <= 0:
            raise ValueError("embedding_dimension must be positive")

    def bulk_insert(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Validate and insert chunks in one transaction."""

        items = list(chunks)
        self._validate(items)
        try:
            self.db.add_all(items)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return items

    def delete_by_document_id(self, document_id: UUID) -> int:
        """Delete every old chunk belonging to a document."""

        try:
            result = self.db.execute(
                delete(Chunk).where(Chunk.document_id == document_id)
            )
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return result.rowcount or 0

    def replace_for_document(
        self, document_id: UUID, chunks: Sequence[Chunk]
    ) -> list[Chunk]:
        """Atomically replace a document's old chunks with a validated batch."""

        items = list(chunks)
        if any(chunk.document_id != document_id for chunk in items):
            raise ValueError("All chunks must belong to the document being replaced")
        self._validate(items)

        try:
            self.db.execute(delete(Chunk).where(Chunk.document_id == document_id))
            self.db.add_all(items)
            self.db.commit()
        except Exception:
            self.db.rollback()
            raise
        return items

    def search_similar(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        query_embedding: Sequence[float],
        candidate_k: int = 20,
        chunk_size: int | None = None,
    ) -> list[VectorSearchResult]:
        """Return the nearest chunks within one user's knowledge base."""

        if not 1 <= candidate_k <= 100:
            raise ValueError("candidate_k must be between 1 and 100")
        vector = [float(value) for value in query_embedding]
        if len(vector) != self.embedding_dimension:
            raise ValueError(
                f"Query embedding has dimension {len(vector)}; "
                f"expected {self.embedding_dimension}"
            )
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("Query embedding contains a non-finite value")
        if chunk_size is not None and chunk_size not in (256, 512, 1024):
            raise ValueError("chunk_size must be one of 256, 512, or 1024")

        cosine_distance = Chunk.embedding.cosine_distance(vector)
        statement = (
            select(
                Chunk,
                Document.filename.label("document_name"),
                cosine_distance.label("cosine_distance"),
            )
            .join(Document, Document.id == Chunk.document_id)
            .where(
                Chunk.user_id == user_id,
                Chunk.knowledge_base_id == knowledge_base_id,
            )
            .order_by(cosine_distance.asc(), Chunk.id.asc())
            .limit(candidate_k)
        )
        if chunk_size is not None:
            statement = statement.where(Chunk.chunk_size == chunk_size)
        rows = self.db.execute(statement).all()
        return [
            VectorSearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                page_number=chunk.page_number,
                heading=chunk.heading,
                vector_score=1.0 - float(distance),
                document_name=document_name,
            )
            for chunk, document_name, distance in rows
        ]

    def missing_indexes(
        self,
        *,
        user_id: UUID,
        knowledge_base_ids: Sequence[UUID],
        chunk_sizes: Sequence[int],
    ) -> list[tuple[UUID, int]]:
        """Return knowledge-base/chunk-size pairs without persisted chunks."""

        knowledge_bases = list(dict.fromkeys(knowledge_base_ids))
        sizes = list(dict.fromkeys(chunk_sizes))
        if any(size not in (256, 512, 1024) for size in sizes):
            raise ValueError("chunk_sizes must contain only 256, 512, or 1024")
        if not knowledge_bases or not sizes:
            return []

        rows = self.db.execute(
            select(Chunk.knowledge_base_id, Chunk.chunk_size)
            .where(
                Chunk.user_id == user_id,
                Chunk.knowledge_base_id.in_(knowledge_bases),
                Chunk.chunk_size.in_(sizes),
            )
            .distinct()
        )
        available = {(knowledge_base_id, size) for knowledge_base_id, size in rows}
        return [
            (knowledge_base_id, size)
            for knowledge_base_id in knowledge_bases
            for size in sizes
            if (knowledge_base_id, size) not in available
        ]

    def _validate(self, chunks: Sequence[Chunk]) -> None:
        for index, chunk in enumerate(chunks):
            if len(chunk.embedding) != self.embedding_dimension:
                raise ValueError(
                    f"Embedding at index {index} has dimension "
                    f"{len(chunk.embedding)}; expected {self.embedding_dimension}"
                )
            if any(
                not math.isfinite(float(value)) for value in chunk.embedding
            ):
                raise ValueError(
                    f"Embedding at index {index} contains a non-finite value"
                )


__all__ = ["ChunkRepository", "VectorSearchResult"]
