"""Allow one document body to be indexed at each supported chunk size.

Revision ID: 20260717_0004
Revises: 20260717_0003
Create Date: 2026-07-17
"""

from collections.abc import Sequence

from alembic import op


revision: str = "20260717_0004"
down_revision: str | None = "20260717_0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Deduplicate documents independently for every chunk-size index."""

    op.drop_constraint(
        "uq_documents_knowledge_base_content_hash",
        "documents",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_documents_knowledge_base_content_hash_chunk_size",
        "documents",
        ["knowledge_base_id", "content_hash", "chunk_size"],
    )


def downgrade() -> None:
    """Restore content-only deduplication within a knowledge base."""

    op.drop_constraint(
        "uq_documents_knowledge_base_content_hash_chunk_size",
        "documents",
        type_="unique",
    )
    op.create_unique_constraint(
        "uq_documents_knowledge_base_content_hash",
        "documents",
        ["knowledge_base_id", "content_hash"],
    )
