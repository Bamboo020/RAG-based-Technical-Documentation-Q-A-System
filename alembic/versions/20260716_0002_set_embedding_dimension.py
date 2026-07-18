"""Constrain chunk embeddings to the configured vector dimension.

Revision ID: 20260716_0002
Revises: 20260716_0001
Create Date: 2026-07-16
"""

from collections.abc import Sequence
import os

from alembic import op


revision: str = "20260716_0002"
down_revision: str | None = "20260716_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _embedding_dimension() -> int:
    raw_dimension = os.getenv("EMBEDDING_DIMENSION", "384")
    try:
        dimension = int(raw_dimension)
    except ValueError as exc:
        raise ValueError("EMBEDDING_DIMENSION must be a positive integer") from exc
    if dimension <= 0:
        raise ValueError("EMBEDDING_DIMENSION must be a positive integer")
    return dimension


def upgrade() -> None:
    """Apply a fixed pgvector typmod to the existing embedding column."""

    dimension = _embedding_dimension()
    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding "
        f"TYPE vector({dimension}) USING embedding::vector({dimension})"
    )


def downgrade() -> None:
    """Restore the unconstrained vector type used by the initial schema."""

    op.execute(
        "ALTER TABLE chunks ALTER COLUMN embedding "
        "TYPE vector USING embedding::vector"
    )
