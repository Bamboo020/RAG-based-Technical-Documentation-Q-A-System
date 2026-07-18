"""Add document import configuration and ready status.

Revision ID: 20260717_0003
Revises: 20260716_0002
Create Date: 2026-07-17
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "20260717_0003"
down_revision: str | None = "20260716_0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Persist chunk size, enforce deduplication, and adopt the ready state."""

    op.add_column(
        "documents",
        sa.Column(
            "chunk_size",
            sa.Integer(),
            server_default="512",
            nullable=False,
        ),
    )
    op.create_check_constraint(
        op.f("ck_documents_chunk_size"),
        "documents",
        "chunk_size IN (256, 512, 1024)",
    )
    op.create_unique_constraint(
        "uq_documents_knowledge_base_content_hash",
        "documents",
        ["knowledge_base_id", "content_hash"],
    )
    op.drop_constraint(
        op.f("ck_documents_status"), "documents", type_="check"
    )
    op.execute("UPDATE documents SET status = 'ready' WHERE status = 'completed'")
    op.create_check_constraint(
        op.f("ck_documents_status"),
        "documents",
        "status IN ('pending', 'processing', 'ready', 'failed')",
    )


def downgrade() -> None:
    """Restore the original document fields and completed state."""

    op.drop_constraint(
        op.f("ck_documents_status"), "documents", type_="check"
    )
    op.execute("UPDATE documents SET status = 'completed' WHERE status = 'ready'")
    op.create_check_constraint(
        op.f("ck_documents_status"),
        "documents",
        "status IN ('pending', 'processing', 'completed', 'failed')",
    )
    op.drop_constraint(
        "uq_documents_knowledge_base_content_hash",
        "documents",
        type_="unique",
    )
    op.drop_constraint(
        op.f("ck_documents_chunk_size"), "documents", type_="check"
    )
    op.drop_column("documents", "chunk_size")
