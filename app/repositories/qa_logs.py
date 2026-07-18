"""Persistence operations for completed question-answer requests."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy.orm import Session

from app.models import QALog


class QALogRepository:
    """Write auditable question, answer, citation, and metrics snapshots."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        user_id: UUID,
        knowledge_base_id: UUID,
        question: str,
        answer: str,
        citations: list[dict[str, Any]],
        metrics: dict[str, Any],
    ) -> QALog:
        """Persist one completed QA request atomically."""

        qa_log = QALog(
            user_id=user_id,
            knowledge_base_id=knowledge_base_id,
            question=question,
            answer=answer,
            citations=citations,
            metrics=metrics,
        )
        try:
            self.db.add(qa_log)
            self.db.commit()
            self.db.refresh(qa_log)
        except Exception:
            self.db.rollback()
            raise
        return qa_log


__all__ = ["QALogRepository"]
