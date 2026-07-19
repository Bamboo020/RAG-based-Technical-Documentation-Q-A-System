"""Enforce consistency across redundant ownership columns.

Revision ID: 20260719_0006
Revises: 20260719_0005
Create Date: 2026-07-19
"""

from collections.abc import Sequence

from alembic import op


revision: str = "20260719_0006"
down_revision: str | None = "20260719_0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Replace independent ownership foreign keys with composite constraints."""

    op.create_unique_constraint(
        "uq_knowledge_bases_id_user",
        "knowledge_bases",
        ["id", "user_id"],
    )
    op.create_unique_constraint(
        "uq_documents_id_user_knowledge_base",
        "documents",
        ["id", "user_id", "knowledge_base_id"],
    )

    op.drop_constraint(
        "fk_documents_knowledge_base_id_knowledge_bases",
        "documents",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_chunks_knowledge_base_id_knowledge_bases",
        "chunks",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_chunks_document_id_documents",
        "chunks",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_qa_logs_knowledge_base_id_knowledge_bases",
        "qa_logs",
        type_="foreignkey",
    )

    op.create_foreign_key(
        "fk_documents_knowledge_base_owner",
        "documents",
        "knowledge_bases",
        ["knowledge_base_id", "user_id"],
        ["id", "user_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunks_knowledge_base_owner",
        "chunks",
        "knowledge_bases",
        ["knowledge_base_id", "user_id"],
        ["id", "user_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunks_document_owner",
        "chunks",
        "documents",
        ["document_id", "user_id", "knowledge_base_id"],
        ["id", "user_id", "knowledge_base_id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_qa_logs_knowledge_base_owner",
        "qa_logs",
        "knowledge_bases",
        ["knowledge_base_id", "user_id"],
        ["id", "user_id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    """Restore the original independent foreign keys."""

    op.drop_constraint(
        "fk_qa_logs_knowledge_base_owner",
        "qa_logs",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_chunks_document_owner",
        "chunks",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_chunks_knowledge_base_owner",
        "chunks",
        type_="foreignkey",
    )
    op.drop_constraint(
        "fk_documents_knowledge_base_owner",
        "documents",
        type_="foreignkey",
    )

    op.create_foreign_key(
        "fk_documents_knowledge_base_id_knowledge_bases",
        "documents",
        "knowledge_bases",
        ["knowledge_base_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunks_knowledge_base_id_knowledge_bases",
        "chunks",
        "knowledge_bases",
        ["knowledge_base_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_chunks_document_id_documents",
        "chunks",
        "documents",
        ["document_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.create_foreign_key(
        "fk_qa_logs_knowledge_base_id_knowledge_bases",
        "qa_logs",
        "knowledge_bases",
        ["knowledge_base_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.drop_constraint(
        "uq_documents_id_user_knowledge_base",
        "documents",
        type_="unique",
    )
    op.drop_constraint(
        "uq_knowledge_bases_id_user",
        "knowledge_bases",
        type_="unique",
    )
