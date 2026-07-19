"""Add an HNSW cosine index for chunk retrieval.

Revision ID: 20260719_0005
Revises: 20260717_0004
Create Date: 2026-07-19
"""

from collections.abc import Sequence

from alembic import op


revision: str = "20260719_0005"
down_revision: str | None = "20260717_0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


INDEX_NAME = "ix_chunks_embedding_hnsw"


def upgrade() -> None:
    """Create an approximate-nearest-neighbour index for cosine search."""

    op.execute(
        f"""
        CREATE INDEX {INDEX_NAME}
        ON chunks USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64)
        """
    )


def downgrade() -> None:
    """Remove the HNSW index without changing stored vectors."""

    op.drop_index(INDEX_NAME, table_name="chunks")

