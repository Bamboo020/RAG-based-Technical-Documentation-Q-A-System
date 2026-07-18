"""Background orchestration for parsing, chunking, and document indexing."""

from __future__ import annotations

from collections.abc import Callable
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.models import Chunk, Document
from app.repositories.chunks import ChunkRepository
from app.services.chunk_embeddings import ChunkEmbeddingService
from app.services.chunking import StructureAwareTextSplitter
from app.services.embeddings import EmbeddingProvider
from app.services.loaders import LoaderFactory, ParsedDocument


SessionFactory = Callable[[], Session]


def process_uploaded_document(
    session_factory: SessionFactory,
    provider: EmbeddingProvider,
    *,
    document_id: UUID,
    source_type: str,
    content: bytes,
    source_name: str,
) -> None:
    """Parse uploaded bytes and run the shared indexing pipeline."""

    def load() -> ParsedDocument:
        return LoaderFactory.create(source_type).load(
            content,
            source_name=source_name,
        )

    _process_document(session_factory, provider, document_id, load)


def process_parsed_document(
    session_factory: SessionFactory,
    provider: EmbeddingProvider,
    *,
    document_id: UUID,
    parsed_document: ParsedDocument,
) -> None:
    """Run chunking and indexing for a source parsed during request validation."""

    _process_document(
        session_factory,
        provider,
        document_id,
        lambda: parsed_document,
    )


def _process_document(
    session_factory: SessionFactory,
    provider: EmbeddingProvider,
    document_id: UUID,
    load_document: Callable[[], ParsedDocument],
) -> None:
    """Move one document through processing and persist failures for inspection."""

    with session_factory() as db:
        document = db.get(Document, document_id)
        if document is None:
            return

        document.status = "processing"
        document.error_message = None
        db.commit()

        try:
            parsed_document = load_document()
            splitter = StructureAwareTextSplitter(
                provider.tokenizer,
                chunk_size=document.chunk_size,
            )
            chunks = splitter.split_document(parsed_document)
            if not chunks:
                raise ValueError("Document did not produce any non-empty chunks")

            repository = ChunkRepository(
                db,
                embedding_dimension=provider.dimension,
            )
            ChunkEmbeddingService(provider, repository).embed_and_store(
                chunks,
                user_id=document.user_id,
                knowledge_base_id=document.knowledge_base_id,
                document_id=document.id,
            )
            document.status = "ready"
            document.error_message = None
            db.commit()
        except Exception as exc:
            db.rollback()
            failed_document = db.get(Document, document_id)
            if failed_document is None:
                return

            try:
                db.execute(delete(Chunk).where(Chunk.document_id == document_id))
                failed_document.status = "failed"
                failed_document.error_message = _error_message(exc)
                db.commit()
            except Exception:
                db.rollback()
                raise


def _error_message(exc: Exception) -> str:
    message = str(exc).strip()
    return message or exc.__class__.__name__


__all__ = ["process_parsed_document", "process_uploaded_document"]
