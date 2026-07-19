"""Opt-in integration checks against migrated PostgreSQL with pgvector."""

from __future__ import annotations

import os
from uuid import uuid4

import pytest
from sqlalchemy import Engine, create_engine, delete, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models import Chunk, Document, KnowledgeBase, User
from app.repositories.chunks import ChunkRepository


TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "").strip()
pytestmark = pytest.mark.postgres


@pytest.fixture(scope="module")
def postgres_engine() -> Engine:
    """Connect only when an explicit disposable integration database is supplied."""

    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not configured")
    engine = create_engine(TEST_DATABASE_URL, pool_pre_ping=True)
    if engine.dialect.name != "postgresql":
        engine.dispose()
        pytest.skip("TEST_DATABASE_URL must point to PostgreSQL")
    try:
        yield engine
    finally:
        engine.dispose()


def test_migrated_postgres_performs_scoped_pgvector_search(
    postgres_engine: Engine,
) -> None:
    """Exercise vector persistence, cosine search, isolation, and the HNSW index."""

    suffix = uuid4().hex
    owner_id = uuid4()
    other_user_id = uuid4()
    owner_knowledge_base_id = uuid4()
    other_knowledge_base_id = uuid4()
    owner_document_id = uuid4()
    other_document_id = uuid4()
    expected_chunk_id = uuid4()
    dimension = 384

    with Session(postgres_engine) as db:
        try:
            db.add_all(
                [
                    User(id=owner_id, username=f"pg-owner-{suffix}"),
                    User(id=other_user_id, username=f"pg-other-{suffix}"),
                    KnowledgeBase(
                        id=owner_knowledge_base_id,
                        user_id=owner_id,
                        name=f"pg-owner-kb-{suffix}",
                    ),
                    KnowledgeBase(
                        id=other_knowledge_base_id,
                        user_id=other_user_id,
                        name=f"pg-other-kb-{suffix}",
                    ),
                ]
            )
            db.flush()
            db.add_all(
                [
                    Document(
                        id=owner_document_id,
                        user_id=owner_id,
                        knowledge_base_id=owner_knowledge_base_id,
                        filename="owner.md",
                        source_type="markdown",
                        content_hash="1" * 64,
                        chunk_size=512,
                        status="ready",
                    ),
                    Document(
                        id=other_document_id,
                        user_id=other_user_id,
                        knowledge_base_id=other_knowledge_base_id,
                        filename="other.md",
                        source_type="markdown",
                        content_hash="2" * 64,
                        chunk_size=512,
                        status="ready",
                    ),
                ]
            )
            db.flush()

            matching_vector = [1.0] + [0.0] * (dimension - 1)
            different_vector = [0.0, 1.0] + [0.0] * (dimension - 2)
            db.add_all(
                [
                    Chunk(
                        id=expected_chunk_id,
                        user_id=owner_id,
                        knowledge_base_id=owner_knowledge_base_id,
                        document_id=owner_document_id,
                        content="owner matching chunk",
                        chunk_index=0,
                        chunk_size=512,
                        overlap=64,
                        embedding=matching_vector,
                    ),
                    Chunk(
                        user_id=owner_id,
                        knowledge_base_id=owner_knowledge_base_id,
                        document_id=owner_document_id,
                        content="owner non-matching chunk",
                        chunk_index=1,
                        chunk_size=512,
                        overlap=64,
                        embedding=different_vector,
                    ),
                    Chunk(
                        user_id=other_user_id,
                        knowledge_base_id=other_knowledge_base_id,
                        document_id=other_document_id,
                        content="other user's matching chunk",
                        chunk_index=0,
                        chunk_size=512,
                        overlap=64,
                        embedding=matching_vector,
                    ),
                ]
            )
            db.commit()

            db.add(
                Chunk(
                    user_id=owner_id,
                    knowledge_base_id=owner_knowledge_base_id,
                    document_id=other_document_id,
                    content="inconsistent ownership must be rejected",
                    chunk_index=99,
                    chunk_size=512,
                    overlap=64,
                    embedding=matching_vector,
                )
            )
            with pytest.raises(IntegrityError):
                db.commit()
            db.rollback()

            results = ChunkRepository(
                db,
                embedding_dimension=dimension,
            ).search_similar(
                user_id=owner_id,
                knowledge_base_id=owner_knowledge_base_id,
                query_embedding=matching_vector,
                candidate_k=10,
                chunk_size=512,
            )

            assert [result.chunk_id for result in results][:1] == [expected_chunk_id]
            assert {result.document_name for result in results} == {"owner.md"}
            assert all(result.vector_score >= 0.0 for result in results)

            index_definition = db.scalar(
                text(
                    "SELECT indexdef FROM pg_indexes "
                    "WHERE schemaname = current_schema() "
                    "AND indexname = 'ix_chunks_embedding_hnsw'"
                )
            )
            assert index_definition is not None
            assert "USING hnsw" in index_definition
            assert "vector_cosine_ops" in index_definition
        finally:
            db.rollback()
            db.execute(
                delete(User).where(User.id.in_([owner_id, other_user_id]))
            )
            db.commit()
