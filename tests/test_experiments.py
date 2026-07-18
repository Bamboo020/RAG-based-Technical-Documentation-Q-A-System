"""Tests for the T16 experiment matrix, progress, and recommendation."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from uuid import UUID, uuid4

import pytest

from app.repositories.evaluation_results import EvaluationResultRepository
from app.services.evaluation import OfflineEvaluationEngine
from app.services.experiments import (
    ChunkIndexChecker,
    ExperimentConfiguration,
    ExperimentMatrixService,
    MissingChunkIndexesError,
    full_experiment_matrix,
    recommend_configuration,
)


class CapturingRepository:
    def __init__(self) -> None:
        self.created: list[dict[str, Any]] = []
        self.updates: list[dict[str, Any]] = []

    def create(self, **values: Any) -> object:
        self.created.append(deepcopy(values))
        return object()

    def update_metrics(self, **values: Any) -> object:
        self.updates.append(deepcopy(values))
        return object()


class FixedIndexChecker:
    def __init__(self, missing: list[tuple[UUID, int]] | None = None) -> None:
        self.missing = missing or []
        self.calls: list[dict[str, Any]] = []

    def missing_indexes(self, **values: Any) -> list[tuple[UUID, int]]:
        self.calls.append(values)
        return self.missing


class FixedEvaluationEngine:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def run(self, **values: Any) -> object:
        self.calls.append(values)
        top_k = values["top_k"]
        use_rerank = values["use_rerank"]
        return SimpleNamespace(
            run_id=uuid4(),
            metrics={
                f"recall@{top_k}": 0.8,
                "mrr": 0.9 if use_rerank else 0.7,
                "average_latency_ms": 25.0 if use_rerank else 10.0,
                "p95_latency_ms": 30.0 if use_rerank else 15.0,
                "average_cost": 0.02 if use_rerank else 0.01,
            },
        )


def _dataset(path: Path, knowledge_base_id: UUID) -> Path:
    path.write_text(
        json.dumps(
            [
                {
                    "id": "one",
                    "knowledge_base_id": str(knowledge_base_id),
                    "question": "Where?",
                    "expected_sources": [{"document_name": "guide.md"}],
                    "reference_answer": "In the guide.",
                    "tags": ["single_document_fact"],
                }
            ]
        ),
        encoding="utf-8",
    )
    return path


def test_full_matrix_contains_all_18_unique_configurations() -> None:
    matrix = full_experiment_matrix()

    assert len(matrix) == 18
    assert len(set(matrix)) == 18
    assert {item.chunk_size for item in matrix} == {256, 512, 1024}
    assert {item.top_k for item in matrix} == {3, 5, 10}
    assert {item.use_rerank for item in matrix} == {False, True}


def test_matrix_saves_parent_progress_and_each_configuration(tmp_path: Path) -> None:
    knowledge_base_id = uuid4()
    user_id = uuid4()
    questions_path = _dataset(tmp_path / "questions.json", knowledge_base_id)
    repository = CapturingRepository()
    checker = FixedIndexChecker()
    engine = FixedEvaluationEngine()
    configurations = [
        ExperimentConfiguration(256, 3, False),
        ExperimentConfiguration(256, 3, True),
    ]
    service = ExperimentMatrixService(
        evaluation_engine=cast(OfflineEvaluationEngine, engine),
        result_repository=cast(EvaluationResultRepository, repository),
        index_checker=cast(ChunkIndexChecker, checker),
    )

    matrix_run_id = service.run(
        user_id=user_id,
        questions_path=questions_path,
        configurations=configurations,
    )

    assert repository.created[0]["run_id"] == matrix_run_id
    assert repository.created[0]["configuration"]["kind"] == "experiment_matrix"
    assert checker.calls == [
        {
            "user_id": user_id,
            "knowledge_base_ids": [knowledge_base_id],
            "chunk_sizes": [256],
        }
    ]
    assert [call["chunk_size"] for call in engine.calls] == [256, 256]
    assert all(
        call["configuration_metadata"]["matrix_run_id"] == str(matrix_run_id)
        for call in engine.calls
    )
    final = repository.updates[-1]["metrics"]
    assert final["status"] == "completed"
    assert final["completed_count"] == 2
    assert final["failed_count"] == 0
    assert len(final["results"]) == 2
    assert final["recommendation"]["use_rerank"] is True


def test_matrix_refuses_to_run_when_exact_chunk_index_is_missing(
    tmp_path: Path,
) -> None:
    knowledge_base_id = uuid4()
    questions_path = _dataset(tmp_path / "questions.json", knowledge_base_id)
    missing = [(knowledge_base_id, 1024)]
    repository = CapturingRepository()
    engine = FixedEvaluationEngine()
    service = ExperimentMatrixService(
        evaluation_engine=cast(OfflineEvaluationEngine, engine),
        result_repository=cast(EvaluationResultRepository, repository),
        index_checker=cast(ChunkIndexChecker, FixedIndexChecker(missing)),
    )

    with pytest.raises(MissingChunkIndexesError, match="chunk_size=1024"):
        service.run(
            user_id=uuid4(),
            questions_path=questions_path,
            configurations=[ExperimentConfiguration(1024, 5, False)],
        )

    assert engine.calls == []
    assert repository.created == []


def test_recommendation_is_quality_first_then_cost_and_latency() -> None:
    results = [
        {
            "chunk_size": 256,
            "top_k": 3,
            "use_rerank": False,
            "quality_score": 0.8,
            "average_cost": 0.02,
            "average_latency_ms": 8.0,
        },
        {
            "chunk_size": 512,
            "top_k": 5,
            "use_rerank": True,
            "quality_score": 0.9,
            "average_cost": 0.03,
            "average_latency_ms": 20.0,
        },
        {
            "chunk_size": 1024,
            "top_k": 10,
            "use_rerank": False,
            "quality_score": 0.9,
            "average_cost": 0.01,
            "average_latency_ms": 30.0,
        },
    ]

    recommendation = recommend_configuration(results)

    assert recommendation is not None
    assert recommendation["chunk_size"] == 1024
    assert recommendation["top_k"] == 10
