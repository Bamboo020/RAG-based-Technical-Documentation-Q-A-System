"""Tests for startup recovery of interrupted document imports."""

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.database import Base
from app.models import Chunk, Document, KnowledgeBase, User
from app.services.operations import (
    INTERRUPTED_IMPORT_MESSAGE,
    fail_interrupted_document_imports,
)


TABLES = [User.__table__, KnowledgeBase.__table__, Document.__table__, Chunk.__table__]


def test_startup_marks_interrupted_imports_failed_and_removes_partial_chunks() -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine, tables=TABLES)
    with Session(engine) as db:
        user = User(username="recovery-user")
        db.add(user)
        db.flush()
        knowledge_base = KnowledgeBase(user_id=user.id, name="Recovery")
        db.add(knowledge_base)
        db.flush()
        interrupted = Document(
            user_id=user.id,
            knowledge_base_id=knowledge_base.id,
            filename="interrupted.md",
            source_type="markdown",
            content_hash="a" * 64,
            chunk_size=512,
            status="processing",
        )
        ready = Document(
            user_id=user.id,
            knowledge_base_id=knowledge_base.id,
            filename="ready.md",
            source_type="markdown",
            content_hash="b" * 64,
            chunk_size=512,
            status="ready",
        )
        db.add_all([interrupted, ready])
        db.flush()
        db.add(
            Chunk(
                user_id=user.id,
                knowledge_base_id=knowledge_base.id,
                document_id=interrupted.id,
                content="partial",
                chunk_index=0,
                chunk_size=512,
                overlap=64,
                embedding=[0.0, 0.0, 0.0],
            )
        )
        db.commit()
        interrupted_id = interrupted.id
        ready_id = ready.id

    assert fail_interrupted_document_imports(engine) == 1

    with Session(engine) as db:
        recovered = db.get(Document, interrupted_id)
        assert recovered is not None
        assert recovered.status == "failed"
        assert recovered.error_message == INTERRUPTED_IMPORT_MESSAGE
        assert db.get(Document, ready_id).status == "ready"  # type: ignore[union-attr]
        assert list(db.scalars(select(Chunk))) == []

    Base.metadata.drop_all(engine, tables=reversed(TABLES))
    engine.dispose()
