"""Persistence operations for offline evaluation runs."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import EvaluationResult


class EvaluationResultRepository:
    """Write one configuration and metrics snapshot per evaluation run."""

    def __init__(self, db: Session) -> None:
        self.db = db

    def create(
        self,
        *,
        run_id: UUID,
        configuration: dict[str, Any],
        metrics: dict[str, Any],
    ) -> EvaluationResult:
        """Persist a completed evaluation run atomically."""

        result = EvaluationResult(
            run_id=run_id,
            configuration=configuration,
            metrics=metrics,
        )
        try:
            self.db.add(result)
            self.db.commit()
            self.db.refresh(result)
        except Exception:
            self.db.rollback()
            raise
        return result

    def update_metrics(
        self,
        *,
        run_id: UUID,
        metrics: dict[str, Any],
    ) -> EvaluationResult:
        """Replace the progress snapshot for one experiment matrix."""

        result = self.get_by_run_id(run_id)
        if result is None:
            raise ValueError(f"Evaluation run not found: {run_id}")
        try:
            result.metrics = metrics
            self.db.commit()
            self.db.refresh(result)
        except Exception:
            self.db.rollback()
            raise
        return result

    def get_by_run_id(self, run_id: UUID) -> EvaluationResult | None:
        """Return one result by its externally stable run id."""

        return self.db.scalar(
            select(EvaluationResult).where(EvaluationResult.run_id == run_id)
        )

    def get_owned_matrix(
        self,
        *,
        run_id: UUID,
        user_id: UUID,
    ) -> EvaluationResult | None:
        """Return a matrix parent record owned by the simplified user."""

        return self.db.scalar(
            select(EvaluationResult).where(
                EvaluationResult.run_id == run_id,
                EvaluationResult.configuration["kind"].astext
                == "experiment_matrix",
                EvaluationResult.configuration["user_id"].astext
                == str(user_id),
            )
        )

    def list_owned_matrices(self, user_id: UUID) -> list[EvaluationResult]:
        """List newest experiment matrices owned by one user."""

        statement = (
            select(EvaluationResult)
            .where(
                EvaluationResult.configuration["kind"].astext
                == "experiment_matrix",
                EvaluationResult.configuration["user_id"].astext
                == str(user_id),
            )
            .order_by(EvaluationResult.created_at.desc(), EvaluationResult.id.desc())
        )
        return list(self.db.scalars(statement))


__all__ = ["EvaluationResultRepository"]
