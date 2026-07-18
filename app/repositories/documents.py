"""Ownership-scoped persistence operations for imported documents."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.models import Chunk, Document


def create_document(
    db: Session,
    *,
    user_id: UUID,
    knowledge_base_id: UUID,
    filename: str,
    source_type: str,
    source_url: str | None,
    content_hash: str,
    chunk_size: int,
) -> Document:
    """Create a pending document before its background processing starts."""

    document = Document(
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        filename=filename,
        source_type=source_type,
        source_url=source_url,
        content_hash=content_hash,
        chunk_size=chunk_size,
        status="pending",
    )
    db.add(document)
    db.commit()
    db.refresh(document)
    return document


def find_document_by_hash(
    db: Session,
    *,
    knowledge_base_id: UUID,
    content_hash: str,
    chunk_size: int,
) -> Document | None:
    """Find duplicate content for one knowledge base and index size."""

    return db.scalar(
        select(Document).where(
            Document.knowledge_base_id == knowledge_base_id,
            Document.content_hash == content_hash,
            Document.chunk_size == chunk_size,
        )
    )


def list_owned_documents(
    db: Session,
    *,
    user_id: UUID,
    knowledge_base_id: UUID | None = None,
) -> list[Document]:
    """List the current user's documents, optionally within one knowledge base."""

    statement = select(Document).where(Document.user_id == user_id)
    if knowledge_base_id is not None:
        statement = statement.where(
            Document.knowledge_base_id == knowledge_base_id
        )
    statement = statement.order_by(Document.created_at, Document.id)
    return list(db.scalars(statement))


def get_owned_document(
    db: Session,
    document_id: UUID,
    user_id: UUID,
) -> Document | None:
    """Return a document only when it belongs to the current user."""

    return db.scalar(
        select(Document).where(
            Document.id == document_id,
            Document.user_id == user_id,
        )
    )


def count_chunks_by_document(
    db: Session,
    document_ids: Sequence[UUID],
) -> dict[UUID, int]:
    """Return chunk counts without loading chunk contents or embeddings."""

    if not document_ids:
        return {}
    rows = db.execute(
        select(Chunk.document_id, func.count(Chunk.id))
        .where(Chunk.document_id.in_(document_ids))
        .group_by(Chunk.document_id)
    )
    return {document_id: int(count) for document_id, count in rows}


def delete_document(db: Session, document: Document) -> None:
    """Delete a document and all chunks in one transaction."""

    try:
        db.execute(delete(Chunk).where(Chunk.document_id == document.id))
        db.delete(document)
        db.commit()
    except Exception:
        db.rollback()
        raise


__all__ = [
    "count_chunks_by_document",
    "create_document",
    "delete_document",
    "find_document_by_hash",
    "get_owned_document",
    "list_owned_documents",
]
