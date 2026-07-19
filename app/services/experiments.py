"""Experiment-matrix orchestration built on the offline evaluation engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol
from uuid import UUID, uuid4

from app.repositories.evaluation_results import EvaluationResultRepository
from app.services.evaluation import OfflineEvaluationEngine, load_evaluation_cases


EXPERIMENT_CHUNK_SIZES = (256, 512, 1024)
EXPERIMENT_TOP_K_VALUES = (3, 5, 10)
EXPERIMENT_RERANK_VALUES = (False, True)


@dataclass(frozen=True, slots=True)
class ExperimentConfiguration:
    """One supported point in the T16 experiment matrix."""

    chunk_size: int
    top_k: int
    use_rerank: bool

    def __post_init__(self) -> None:
        if self.chunk_size not in EXPERIMENT_CHUNK_SIZES:
            raise ValueError("chunk_size must be one of 256, 512, or 1024")
        if self.top_k not in EXPERIMENT_TOP_K_VALUES:
            raise ValueError("top_k must be one of 3, 5, or 10")


class ChunkIndexChecker(Protocol):
    """Boundary that verifies real index data exists before evaluation."""

    def missing_indexes(
        self,
        *,
        user_id: UUID,
        knowledge_base_ids: list[UUID],
        chunk_sizes: list[int],
    ) -> list[tuple[UUID, int]]: ...


class MissingChunkIndexesError(ValueError):
    """Raised when a requested configuration has no matching chunk index."""

    def __init__(self, missing: list[tuple[UUID, int]]) -> None:
        self.missing = missing
        pairs = ", ".join(
            f"knowledge_base={knowledge_base_id}, chunk_size={chunk_size}"
            for knowledge_base_id, chunk_size in missing
        )
        super().__init__(
            "Missing chunk indexes for the requested experiment: " + pairs
        )


def full_experiment_matrix() -> list[ExperimentConfiguration]:
    """Return the stable 3 x 3 x 2 matrix in execution order."""

    return [
        ExperimentConfiguration(chunk_size, top_k, use_rerank)
        for chunk_size in EXPERIMENT_CHUNK_SIZES
        for top_k in EXPERIMENT_TOP_K_VALUES
        for use_rerank in EXPERIMENT_RERANK_VALUES
    ]


class ExperimentMatrixService:
    """Run one or all matrix configurations while persisting every step."""

    def __init__(
        self,
        *,
        evaluation_engine: OfflineEvaluationEngine,
        result_repository: EvaluationResultRepository,
        index_checker: ChunkIndexChecker,
    ) -> None:
        self.evaluation_engine = evaluation_engine
        self.result_repository = result_repository
        self.index_checker = index_checker

    def run(
        self,
        *,
        user_id: UUID,
        questions_path: Path | str,
        configurations: list[ExperimentConfiguration],
    ) -> UUID:
        """Preflight indexes, execute configurations, and save matrix progress."""

        if not configurations:
            raise ValueError("configurations must not be empty")
        if len(configurations) != len(set(configurations)):
            raise ValueError("configurations must not contain duplicates")

        dataset_path = Path(questions_path)
        cases = load_evaluation_cases(dataset_path)
        knowledge_base_ids = list(
            dict.fromkeys(case.knowledge_base_id for case in cases)
        )
        chunk_sizes = list(
            dict.fromkeys(configuration.chunk_size for configuration in configurations)
        )
        missing = self.index_checker.missing_indexes(
            user_id=user_id,
            knowledge_base_ids=knowledge_base_ids,
            chunk_sizes=chunk_sizes,
        )
        if missing:
            raise MissingChunkIndexesError(missing)

        matrix_run_id = uuid4()
        parent_configuration = {
            "kind": "experiment_matrix",
            "user_id": str(user_id),
            "questions_path": str(dataset_path),
            "configurations": [asdict(configuration) for configuration in configurations],
            "total_count": len(configurations),
        }
        progress = _initial_progress(len(configurations))
        self.result_repository.create(
            run_id=matrix_run_id,
            configuration=parent_configuration,
            metrics=progress,
        )

        for configuration in configurations:
            progress["status"] = "running"
            progress["current_configuration"] = asdict(configuration)
            self._save_progress(matrix_run_id, progress)
            try:
                run = self.evaluation_engine.run(
                    questions_path=dataset_path,
                    chunk_size=configuration.chunk_size,
                    top_k=configuration.top_k,
                    use_rerank=configuration.use_rerank,
                    configuration_metadata={
                        "kind": "experiment_configuration",
                        "user_id": str(user_id),
                        "matrix_run_id": str(matrix_run_id),
                    },
                )
            except Exception as exc:
                progress["failed_count"] += 1
                progress["errors"].append(
                    {
                        "configuration": asdict(configuration),
                        "message": _error_message(exc),
                    }
                )
            else:
                progress["completed_count"] += 1
                progress["results"].append(
                    _result_summary(run.run_id, configuration, run.metrics)
                )
            self._save_progress(matrix_run_id, progress)

        progress["current_configuration"] = None
        progress["status"] = _final_status(progress)
        progress["recommendation"] = recommend_configuration(progress["results"])
        self._save_progress(matrix_run_id, progress)
        return matrix_run_id

    def _save_progress(self, run_id: UUID, progress: dict[str, Any]) -> None:
        self.result_repository.update_metrics(
            run_id=run_id,
            metrics={
                **progress,
                "results": list(progress["results"]),
                "errors": list(progress["errors"]),
            },
        )


def recommend_configuration(
    results: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Recommend a quality-first configuration with cost/latency tie-breakers."""

    if not results:
        return None

    def rank(result: dict[str, Any]) -> tuple[float, float, float, int, int]:
        cost = result.get("average_cost")
        return (
            -float(result["quality_score"]),
            float("inf") if cost is None else float(cost),
            float(result["average_latency_ms"]),
            int(result["top_k"]),
            int(result["chunk_size"]),
        )

    best = min(results, key=rank)
    return {
        "chunk_size": best["chunk_size"],
        "top_k": best["top_k"],
        "use_rerank": best["use_rerank"],
        "quality_score": best["quality_score"],
        "average_cost": best.get("average_cost"),
        "average_latency_ms": best["average_latency_ms"],
        "reason": (
            "Highest combined available retrieval and answer-quality score; ties "
            "prefer lower known cost, then lower latency and smaller top_k."
        ),
    }


def _initial_progress(total_count: int) -> dict[str, Any]:
    return {
        "status": "pending",
        "total_count": total_count,
        "completed_count": 0,
        "failed_count": 0,
        "current_configuration": None,
        "results": [],
        "errors": [],
        "recommendation": None,
    }


def _result_summary(
    run_id: UUID,
    configuration: ExperimentConfiguration,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    recall = float(metrics[f"recall@{configuration.top_k}"])
    mrr = float(metrics["mrr"])
    answer_quality = metrics.get("answer_quality_score")
    quality_components = [recall, mrr]
    if answer_quality is not None:
        quality_components.append(float(answer_quality))
    return {
        "run_id": str(run_id),
        **asdict(configuration),
        "recall_at_k": recall,
        "mrr": mrr,
        "average_latency_ms": float(metrics["average_latency_ms"]),
        "p95_latency_ms": float(metrics["p95_latency_ms"]),
        "average_cost": metrics.get("average_cost"),
        "answer_quality_score": answer_quality,
        "quality_score": sum(quality_components) / len(quality_components),
    }


def _final_status(progress: dict[str, Any]) -> str:
    if progress["failed_count"] == 0:
        return "completed"
    if progress["completed_count"] == 0:
        return "failed"
    return "partial"


def _error_message(exc: Exception) -> str:
    return str(exc).strip() or exc.__class__.__name__


__all__ = [
    "EXPERIMENT_CHUNK_SIZES",
    "EXPERIMENT_RERANK_VALUES",
    "EXPERIMENT_TOP_K_VALUES",
    "ChunkIndexChecker",
    "ExperimentConfiguration",
    "ExperimentMatrixService",
    "MissingChunkIndexesError",
    "full_experiment_matrix",
    "recommend_configuration",
]
