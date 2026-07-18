"""Tests for embedded chunk batch persistence and replacement."""

from collections.abc import Generator, Sequence
from uuid import UUID

import pytest
from sqlalchemy import Engine, create_engine, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Chunk, Document, KnowledgeBase, User
from app.repositories.chunks import ChunkRepository
from app.services.chunk_embeddings import ChunkEmbeddingService
from app.services.chunking import TextChunk


TABLES = [User.__table__, KnowledgeBase.__table__, Document.__table__, Chunk.__table__]


@pytest.fixture()
def chunk_database() -> Generator[Engine, None, None]:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=TABLES)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine, tables=reversed(TABLES))
        engine.dispose()


def create_document(db: Session) -> tuple[UUID, UUID, UUID]:
    user = User(username="chunk-owner")
    db.add(user)
    db.flush()
    knowledge_base = KnowledgeBase(user_id=user.id, name="Docs")
    db.add(knowledge_base)
    db.flush()
    document = Document(
        user_id=user.id,
        knowledge_base_id=knowledge_base.id,
        filename="guide.md",
        source_type="markdown",
        content_hash="a" * 64,
    )
    db.add(document)
    db.commit()
    return user.id, knowledge_base.id, document.id


def chunk_model(
    *,
    user_id: UUID,
    knowledge_base_id: UUID,
    document_id: UUID,
    index: int,
) -> Chunk:
    return Chunk(
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        document_id=document_id,
        content=f"chunk {index}",
        chunk_index=index,
        chunk_size=256,
        overlap=32,
        embedding=[float(index), 1.0, 2.0],
    )


def test_repository_bulk_inserts_and_deletes_by_document(
    chunk_database: Engine,
) -> None:
    with Session(chunk_database) as db:
        user_id, knowledge_base_id, document_id = create_document(db)
        repository = ChunkRepository(db, embedding_dimension=3)
        repository.bulk_insert(
            [
                chunk_model(
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    document_id=document_id,
                    index=index,
                )
                for index in range(2)
            ]
        )

        assert len(list(db.scalars(select(Chunk)))) == 2
        assert repository.delete_by_document_id(document_id) == 2
        assert list(db.scalars(select(Chunk))) == []


class FakeEmbeddingProvider:
    dimension = 3

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(index), 0.5, 1.0] for index, _text in enumerate(texts)]


def test_embedding_service_batches_and_replaces_old_document_chunks(
    chunk_database: Engine,
) -> None:
    with Session(chunk_database) as db:
        user_id, knowledge_base_id, document_id = create_document(db)
        repository = ChunkRepository(db, embedding_dimension=3)
        repository.bulk_insert(
            [
                chunk_model(
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    document_id=document_id,
                    index=0,
                )
            ]
        )
        provider = FakeEmbeddingProvider()
        service = ChunkEmbeddingService(provider, repository)
        text_chunks = [
            TextChunk(
                content="first",
                token_count=1,
                page_number=None,
                heading="Intro",
                chunk_index=0,
                chunk_size=256,
                overlap=32,
            ),
            TextChunk(
                content="second",
                token_count=1,
                page_number=2,
                heading=None,
                chunk_index=1,
                chunk_size=256,
                overlap=32,
            ),
        ]

        stored = service.embed_and_store(
            text_chunks,
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
        )

        assert provider.calls == [["first", "second"]]
        assert [chunk.content for chunk in stored] == ["first", "second"]
        persisted = list(db.scalars(select(Chunk).order_by(Chunk.chunk_index)))
        assert [chunk.content for chunk in persisted] == ["first", "second"]
        assert [chunk.embedding for chunk in persisted] == [
            [0.0, 0.5, 1.0],
            [1.0, 0.5, 1.0],
        ]


def test_repository_rejects_wrong_vector_dimension(chunk_database: Engine) -> None:
    with Session(chunk_database) as db:
        user_id, knowledge_base_id, document_id = create_document(db)
        repository = ChunkRepository(db, embedding_dimension=4)
        chunk = chunk_model(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            document_id=document_id,
            index=0,
        )

        with pytest.raises(ValueError, match="dimension 3; expected 4"):
            repository.bulk_insert([chunk])

        assert list(db.scalars(select(Chunk))) == []
