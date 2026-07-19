"""Operational readiness and interrupted-import recovery helpers."""

from __future__ import annotations

from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Engine, delete, select, text
from sqlalchemy.orm import Session

from app.models import Chunk, Document


INTERRUPTED_IMPORT_MESSAGE = (
    "Import interrupted by an application restart; upload or import it again."
)


def database_readiness_checks(engine: Engine) -> dict[str, str]:
    """Verify connectivity and require the database to be at the Alembic head."""

    expected_revision = ScriptDirectory.from_config(
        Config("alembic.ini")
    ).get_current_head()
    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))
        current_revision = MigrationContext.configure(
            connection
        ).get_current_revision()
    if current_revision != expected_revision:
        raise RuntimeError(
            "Database migration is not current: "
            f"current={current_revision}, expected={expected_revision}"
        )
    return {
        "database": "ok",
        "migration": str(current_revision),
    }


def fail_interrupted_document_imports(engine: Engine) -> int:
    """Fail imports left in transient states by the previous API process."""

    with Session(engine) as db:
        interrupted = list(
            db.scalars(
                select(Document).where(
                    Document.status.in_(("pending", "processing"))
                )
            )
        )
        if not interrupted:
            return 0
        document_ids = [document.id for document in interrupted]
        try:
            db.execute(delete(Chunk).where(Chunk.document_id.in_(document_ids)))
            for document in interrupted:
                document.status = "failed"
                document.error_message = INTERRUPTED_IMPORT_MESSAGE
            db.commit()
        except Exception:
            db.rollback()
            raise
        return len(interrupted)


__all__ = [
    "INTERRUPTED_IMPORT_MESSAGE",
    "database_readiness_checks",
    "fail_interrupted_document_imports",
]
