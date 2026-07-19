"""Regenerate stored chunk embeddings with the currently configured model."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_engine
from app.models import Chunk
from app.services.embeddings import (
    EmbeddingProvider,
    get_database_embedding_dimension,
    get_embedding_provider,
    validate_vectors,
)


def reembed_chunks(
    db: Session,
    provider: EmbeddingProvider,
    *,
    batch_size: int = 32,
    knowledge_base_id: UUID | None = None,
) -> int:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    statement = select(Chunk).order_by(Chunk.id)
    if knowledge_base_id is not None:
        statement = statement.where(Chunk.knowledge_base_id == knowledge_base_id)
    chunks: Sequence[Chunk] = db.scalars(statement).all()

    try:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = provider.embed_batch([chunk.content for chunk in batch])
            validate_vectors(
                vectors,
                expected_count=len(batch),
                expected_dimension=provider.dimension,
            )
            for chunk, vector in zip(batch, vectors, strict=True):
                chunk.embedding = vector
        db.commit()
    except Exception:
        db.rollback()
        raise
    return len(chunks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--knowledge-base-id", type=UUID)
    args = parser.parse_args(argv)

    engine = get_engine()
    provider = get_embedding_provider()
    database_dimension = get_database_embedding_dimension(engine)
    if provider.dimension != database_dimension:
        raise RuntimeError(
            "Embedding dimension mismatch: "
            f"model={provider.dimension}, database={database_dimension}"
        )
    with Session(engine) as db:
        count = reembed_chunks(
            db,
            provider,
            batch_size=args.batch_size,
            knowledge_base_id=args.knowledge_base_id,
        )
    print(f"Re-embedded {count} chunks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
