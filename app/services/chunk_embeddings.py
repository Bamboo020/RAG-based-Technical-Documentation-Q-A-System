"""Create embeddings for text chunks and persist them as one document version."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from app.models import Chunk
from app.repositories.chunks import ChunkRepository
from app.services.chunking import TextChunk
from app.services.embeddings import EmbeddingProvider, validate_vectors


class ChunkEmbeddingService:
    """Bridge structure-aware chunks, batch embedding, and vector persistence."""

    def __init__(
        self,
        provider: EmbeddingProvider,
        repository: ChunkRepository,
    ) -> None:
        if provider.dimension != repository.embedding_dimension:
            raise ValueError(
                "Embedding provider and chunk repository dimensions must match"
            )
        self.provider = provider
        self.repository = repository

    def embed_and_store(
        self,
        chunks: Sequence[TextChunk],
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        document_id: UUID,
    ) -> list[Chunk]:
        """Batch-embed chunks and atomically replace the document's old rows."""

        text_chunks = list(chunks)
        vectors = self.provider.embed_batch(
            [text_chunk.content for text_chunk in text_chunks]
        )
        validate_vectors(
            vectors,
            expected_count=len(text_chunks),
            expected_dimension=self.provider.dimension,
        )

        models = [
            Chunk(
                user_id=user_id,
                knowledge_base_id=knowledge_base_id,
                document_id=document_id,
                content=text_chunk.content,
                page_number=text_chunk.page_number,
                heading=text_chunk.heading,
                chunk_index=text_chunk.chunk_index,
                chunk_size=text_chunk.chunk_size,
                overlap=text_chunk.overlap,
                embedding=vector,
            )
            for text_chunk, vector in zip(text_chunks, vectors, strict=True)
        ]
        return self.repository.replace_for_document(document_id, models)


__all__ = ["ChunkEmbeddingService"]
