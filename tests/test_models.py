"""Tests for the T03 SQLAlchemy database models."""

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB

from app.database import Base
from app.models import Chunk, Document, EvaluationResult, KnowledgeBase, QALog, User


EXPECTED_COLUMNS = {
    "users": {"id", "username", "created_at"},
    "knowledge_bases": {"id", "user_id", "name", "description", "created_at"},
    "documents": {
        "id",
        "user_id",
        "knowledge_base_id",
        "filename",
        "source_type",
        "source_url",
        "content_hash",
        "chunk_size",
        "status",
        "error_message",
        "created_at",
    },
    "chunks": {
        "id",
        "user_id",
        "knowledge_base_id",
        "document_id",
        "content",
        "page_number",
        "heading",
        "chunk_index",
        "chunk_size",
        "overlap",
        "embedding",
        "created_at",
    },
    "qa_logs": {
        "id",
        "user_id",
        "knowledge_base_id",
        "question",
        "answer",
        "citations",
        "metrics",
        "created_at",
    },
    "evaluation_results": {
        "id",
        "run_id",
        "configuration",
        "metrics",
        "created_at",
    },
}


def test_metadata_contains_exact_t03_tables_and_columns() -> None:
    assert set(Base.metadata.tables) == set(EXPECTED_COLUMNS)

    for table_name, expected_columns in EXPECTED_COLUMNS.items():
        assert set(Base.metadata.tables[table_name].columns.keys()) == expected_columns


def test_models_use_expected_specialized_column_types() -> None:
    assert isinstance(Chunk.__table__.c.embedding.type, Vector)
    assert isinstance(QALog.__table__.c.citations.type, JSONB)
    assert isinstance(QALog.__table__.c.metrics.type, JSONB)
    assert isinstance(EvaluationResult.__table__.c.configuration.type, JSONB)
    assert isinstance(EvaluationResult.__table__.c.metrics.type, JSONB)

    for table in Base.metadata.tables.values():
        created_at = table.c.created_at
        assert isinstance(created_at.type, DateTime)
        assert created_at.type.timezone is True
        assert created_at.nullable is False


def test_ownership_foreign_keys_are_present_and_cascade_on_delete() -> None:
    expected_targets = {
        ("knowledge_bases", "user_id"): "users.id",
        ("documents", "user_id"): "users.id",
        ("documents", "knowledge_base_id"): "knowledge_bases.id",
        ("chunks", "user_id"): "users.id",
        ("chunks", "knowledge_base_id"): "knowledge_bases.id",
        ("chunks", "document_id"): "documents.id",
        ("qa_logs", "user_id"): "users.id",
        ("qa_logs", "knowledge_base_id"): "knowledge_bases.id",
    }

    for (table_name, column_name), target in expected_targets.items():
        foreign_keys = Base.metadata.tables[table_name].c[column_name].foreign_keys
        matching = [item for item in foreign_keys if item.target_fullname == target]
        assert len(matching) == 1
        assert matching[0].ondelete == "CASCADE"


def test_filtering_and_join_columns_are_indexed() -> None:
    expected_indexes = {
        "knowledge_bases": {("user_id",)},
        "documents": {("user_id",), ("knowledge_base_id",)},
        "chunks": {("user_id",), ("knowledge_base_id",), ("document_id",)},
        "qa_logs": {("user_id",), ("knowledge_base_id",)},
        "evaluation_results": {("run_id",)},
    }

    for table_name, expected_columns in expected_indexes.items():
        actual_columns = {
            tuple(column.name for column in index.columns)
            for index in Base.metadata.tables[table_name].indexes
        }
        assert actual_columns == expected_columns


def test_uniqueness_constraints_protect_model_identity() -> None:
    assert User.__table__.c.username.unique is True

    knowledge_base_unique_columns = {
        tuple(constraint.columns.keys())
        for constraint in KnowledgeBase.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    chunk_unique_columns = {
        tuple(constraint.columns.keys())
        for constraint in Chunk.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }
    document_unique_columns = {
        tuple(constraint.columns.keys())
        for constraint in Document.__table__.constraints
        if isinstance(constraint, UniqueConstraint)
    }

    assert ("user_id", "name") in knowledge_base_unique_columns
    assert ("id", "user_id") in knowledge_base_unique_columns
    assert (
        "knowledge_base_id",
        "content_hash",
        "chunk_size",
    ) in document_unique_columns
    assert (
        "id",
        "user_id",
        "knowledge_base_id",
    ) in document_unique_columns
    assert ("document_id", "chunk_index") in chunk_unique_columns


def test_relationships_match_the_t03_ownership_graph() -> None:
    assert User.knowledge_bases.property.back_populates == "user"
    assert KnowledgeBase.documents.property.back_populates == "knowledge_base"
    assert Document.chunks.property.back_populates == "document"
    assert QALog.knowledge_base.property.back_populates == "qa_logs"
