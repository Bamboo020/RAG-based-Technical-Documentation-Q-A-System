"""SQLAlchemy models for the RAG application's persisted data."""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


class TimestampMixin:
    """Provide a timezone-aware database creation timestamp."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class UUIDPrimaryKeyMixin:
    """Provide an application-generated UUID primary key."""

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A simplified application user."""

    __tablename__ = "users"

    username: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)

    knowledge_bases: Mapped[list[KnowledgeBase]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    documents: Mapped[list[Document]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="documents,knowledge_base",
    )
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="chunks,document,knowledge_base",
    )
    qa_logs: Mapped[list[QALog]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="knowledge_base,qa_logs",
    )


class KnowledgeBase(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A user-owned boundary for documents and retrieval."""

    __tablename__ = "knowledge_bases"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_knowledge_bases_user_name"),
        UniqueConstraint("id", "user_id", name="uq_knowledge_bases_id_user"),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)

    user: Mapped[User] = relationship(back_populates="knowledge_bases")
    documents: Mapped[list[Document]] = relationship(
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="documents,user",
    )
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="chunks,document,user",
    )
    qa_logs: Mapped[list[QALog]] = relationship(
        back_populates="knowledge_base",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="qa_logs,user",
    )


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """An imported source document and its processing state."""

    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint(
            "knowledge_base_id",
            "content_hash",
            "chunk_size",
            name="uq_documents_knowledge_base_content_hash_chunk_size",
        ),
        UniqueConstraint(
            "id",
            "user_id",
            "knowledge_base_id",
            name="uq_documents_id_user_knowledge_base",
        ),
        ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"],
            ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_documents_knowledge_base_owner",
            ondelete="CASCADE",
        ),
        CheckConstraint(
            "source_type IN ('pdf', 'markdown', 'github_readme')",
            name="source_type",
        ),
        CheckConstraint(
            "status IN ('pending', 'processing', 'ready', 'failed')",
            name="status",
        ),
        CheckConstraint(
            "chunk_size IN (256, 512, 1024)",
            name="chunk_size",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    knowledge_base_id: Mapped[UUID] = mapped_column(
        nullable=False,
        index=True,
    )
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    source_url: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    chunk_size: Mapped[int] = mapped_column(
        Integer, nullable=False, default=512, server_default="512"
    )
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="pending", server_default="pending"
    )
    error_message: Mapped[str | None] = mapped_column(Text)

    user: Mapped[User] = relationship(
        back_populates="documents",
        overlaps="documents,knowledge_base",
    )
    knowledge_base: Mapped[KnowledgeBase] = relationship(
        back_populates="documents",
        overlaps="documents,user",
    )
    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
        overlaps="chunks,knowledge_base,user",
    )


class Chunk(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A retrievable document chunk and its vector representation."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "chunk_index", name="uq_chunks_document_chunk_index"
        ),
        ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"],
            ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_chunks_knowledge_base_owner",
            ondelete="CASCADE",
        ),
        ForeignKeyConstraint(
            ["document_id", "user_id", "knowledge_base_id"],
            ["documents.id", "documents.user_id", "documents.knowledge_base_id"],
            name="fk_chunks_document_owner",
            ondelete="CASCADE",
        ),
        CheckConstraint("chunk_index >= 0", name="chunk_index_nonnegative"),
        CheckConstraint("chunk_size > 0", name="chunk_size_positive"),
        CheckConstraint("overlap >= 0", name="overlap_nonnegative"),
        CheckConstraint("overlap < chunk_size", name="overlap_less_than_chunk_size"),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    knowledge_base_id: Mapped[UUID] = mapped_column(
        nullable=False,
        index=True,
    )
    document_id: Mapped[UUID] = mapped_column(
        nullable=False,
        index=True,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer)
    heading: Mapped[str | None] = mapped_column(Text)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False)
    overlap: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding: Mapped[list[float]] = mapped_column(Vector(), nullable=False)

    user: Mapped[User] = relationship(
        back_populates="chunks",
        overlaps="chunks,document,knowledge_base",
    )
    knowledge_base: Mapped[KnowledgeBase] = relationship(
        back_populates="chunks",
        overlaps="chunks,document,user",
    )
    document: Mapped[Document] = relationship(
        back_populates="chunks",
        overlaps="chunks,knowledge_base,user",
    )


class QALog(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A persisted question, answer, citation set, and metrics snapshot."""

    __tablename__ = "qa_logs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["knowledge_base_id", "user_id"],
            ["knowledge_bases.id", "knowledge_bases.user_id"],
            name="fk_qa_logs_knowledge_base_owner",
            ondelete="CASCADE",
        ),
    )

    user_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    knowledge_base_id: Mapped[UUID] = mapped_column(
        nullable=False,
        index=True,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default="[]"
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default="{}"
    )

    user: Mapped[User] = relationship(
        back_populates="qa_logs",
        overlaps="knowledge_base,qa_logs",
    )
    knowledge_base: Mapped[KnowledgeBase] = relationship(
        back_populates="qa_logs",
        overlaps="qa_logs,user",
    )


class EvaluationResult(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Metrics and configuration snapshot for an evaluation run."""

    __tablename__ = "evaluation_results"

    run_id: Mapped[UUID] = mapped_column(Uuid, nullable=False, index=True)
    configuration: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default="{}"
    )
    metrics: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default="{}"
    )
