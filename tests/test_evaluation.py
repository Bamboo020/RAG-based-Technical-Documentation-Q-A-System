"""Tests for T15 offline evaluation metrics and persistence orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest

from app.repositories.chunks import VectorSearchResult
from app.repositories.evaluation_results import EvaluationResultRepository
from app.services.evaluation import (
    AnswerQualityJudgment,
    EvaluationCase,
    EvaluationQuestionRunner,
    LLMAnswerQualityJudge,
    OfflineEvaluationEngine,
    calculate_metrics,
)
from app.services.qa import QAMetrics, QAQueryResult


def _retrieved(
    document_name: str,
    *,
    page_number: int | None = None,
    heading: str | None = None,
    content: str = "fixed content",
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content=content,
        page_number=page_number,
        heading=heading,
        vector_score=0.9,
        document_name=document_name,
    )


def _result(
    retrieved: list[VectorSearchResult],
    *,
    latency_ms: float,
    cost: float | None,
    refused: bool,
    citation_validity: float,
    citation_coverage: float,
) -> QAQueryResult:
    return QAQueryResult(
        answer="refused" if refused else "answer",
        citations=[],
        insufficient_context=refused,
        retrieval_results=retrieved,
        metrics=QAMetrics(
            embedding_ms=1.0,
            retrieval_ms=2.0,
            rerank_ms=0.0,
            generation_ms=3.0,
            total_ms=latency_ms,
            input_tokens=None,
            output_tokens=None,
            estimated_cost=cost,
        ),
        citation_validity=citation_validity,
        citation_coverage=citation_coverage,
    )


def _case(
    case_id: str,
    expected_sources: list[dict[str, Any]],
    *,
    unanswerable: bool = False,
) -> EvaluationCase:
    return EvaluationCase.model_validate(
        {
            "id": case_id,
            "knowledge_base_id": str(uuid4()),
            "question": f"question {case_id}",
            "expected_sources": expected_sources,
            "reference_answer": "reference",
            "tags": ["unanswerable" if unanswerable else "single_document_fact"],
        }
    )


def test_fixed_retrieval_results_verify_all_metric_formulas() -> None:
    first_case = _case(
        "case-1",
        [
            {
                "document_name": "guide.md",
                "page_number": 1,
                "heading": "Intro",
                "keywords": ["keyword present in wrong page"],
            },
            {"document_name": "config.md", "heading": "Settings"},
        ],
    )
    second_case = _case(
        "case-2",
        [{"document_name": "missing.md", "heading": "Required"}],
    )
    refusal_case = _case("case-3", [], unanswerable=True)

    case_results = [
        (
            first_case,
            _result(
                [
                    _retrieved(
                        "guide.md",
                        page_number=2,
                        heading="Intro",
                        content="keyword present in wrong page",
                    ),
                    _retrieved("config.md", heading="Settings"),
                    _retrieved("guide.md", page_number=1, heading="Intro"),
                ],
                latency_ms=10.0,
                cost=0.1,
                refused=False,
                citation_validity=0.8,
                citation_coverage=0.5,
            ),
        ),
        (
            second_case,
            _result(
                [_retrieved("missing.md", heading="Wrong")],
                latency_ms=20.0,
                cost=None,
                refused=True,
                citation_validity=0.0,
                citation_coverage=0.0,
            ),
        ),
        (
            refusal_case,
            _result(
                [],
                latency_ms=100.0,
                cost=0.3,
                refused=True,
                citation_validity=0.0,
                citation_coverage=0.0,
            ),
        ),
    ]

    metrics = calculate_metrics(case_results, top_k=3)

    assert metrics["hit_rate@3"] == pytest.approx(0.5)
    assert metrics["recall@3"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(0.25)
    assert metrics["average_latency_ms"] == pytest.approx(130 / 3)
    assert metrics["p95_latency_ms"] == 100.0
    assert metrics["average_cost"] == pytest.approx(0.2)
    assert metrics["refusal_accuracy"] == pytest.approx(2 / 3)
    assert metrics["citation_validity"] == pytest.approx(0.4)
    assert metrics["citation_coverage"] == pytest.approx(0.25)
    assert metrics["known_cost_case_count"] == 2
    assert metrics["case_results"][0]["first_relevant_rank"] == 2
    assert metrics["case_results"][0]["recall"] == 1.0
    assert metrics["answer_quality_score"] is None
    assert metrics["answer_quality_case_count"] == 0


class FixedJudgeProvider:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def generate_structured(self, messages):
        self.calls.append(messages)
        return {
            "correctness": {"score": 4, "reason": "Matches the reference."},
            "completeness": {"score": 3, "reason": "One minor detail omitted."},
            "relevance": {"score": 4, "reason": "Directly answers the question."},
            "faithfulness": {"score": 4, "reason": "All claims are supported."},
        }


def test_llm_answer_judge_produces_auditable_normalized_metrics() -> None:
    provider = FixedJudgeProvider()
    judge = LLMAnswerQualityJudge(provider, model_name="judge-model")
    judgment = judge.judge(
        question="Where?",
        reference_answer="In the guide.",
        candidate_answer="It is in the guide.",
        retrieved_contexts=[{"document_name": "guide.md", "content": "In guide."}],
    )

    assert judgment.normalized_score == pytest.approx(15 / 16)
    assert judge.metadata == {
        "kind": "llm",
        "model": "judge-model",
        "prompt_version": "v1",
    }
    assert provider.calls

    case = _case("judged", [{"document_name": "guide.md"}])
    result = _result(
        [_retrieved("guide.md")],
        latency_ms=12.0,
        cost=0.01,
        refused=False,
        citation_validity=1.0,
        citation_coverage=1.0,
    )
    metrics = calculate_metrics(
        [(case, result)],
        top_k=1,
        answer_judgments={"judged": judgment},
    )

    assert metrics["answer_correctness"] == 1.0
    assert metrics["answer_completeness"] == 0.75
    assert metrics["answer_faithfulness"] == 1.0
    assert metrics["answer_quality_score"] == pytest.approx(15 / 16)
    assert metrics["answer_quality_case_count"] == 1
    assert metrics["case_results"][0]["answer_quality"]["correctness"]["reason"]


class FixedQuestionRunner:
    def __init__(self, results: list[QAQueryResult]) -> None:
        self.results = iter(results)
        self.calls: list[dict[str, object]] = []

    def query(self, **values: object) -> QAQueryResult:
        self.calls.append(values)
        return next(self.results)


class CapturingEvaluationRepository:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **values: object) -> object:
        self.calls.append(values)
        return object()


def test_engine_loads_configuration_runs_cases_and_persists_result(
    tmp_path: Path,
) -> None:
    knowledge_base_id = uuid4()
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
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
    runner = FixedQuestionRunner(
        [
            _result(
                [_retrieved("guide.md")],
                latency_ms=12.0,
                cost=None,
                refused=False,
                citation_validity=1.0,
                citation_coverage=1.0,
            )
        ]
    )
    repository = CapturingEvaluationRepository()
    engine = OfflineEvaluationEngine(
        cast(EvaluationQuestionRunner, runner),
        cast(EvaluationResultRepository, repository),
    )

    run = engine.run(
        questions_path=questions_path,
        chunk_size=512,
        top_k=5,
        use_rerank=True,
    )

    assert run.configuration == {
        "questions_path": str(questions_path),
        "chunk_size": 512,
        "top_k": 5,
        "use_rerank": True,
        "case_count": 1,
    }
    assert run.metrics["hit_rate@5"] == 1.0
    assert run.metrics["average_cost"] is None
    assert runner.calls == [
        {
            "knowledge_base_id": knowledge_base_id,
            "question": "Where?",
            "top_k": 5,
            "use_rerank": True,
            "chunk_size": 512,
        }
    ]
    assert repository.calls == [
        {
            "run_id": run.run_id,
            "configuration": run.configuration,
            "metrics": run.metrics,
        }
    ]


def test_repeated_evaluations_create_distinct_run_ids(tmp_path: Path) -> None:
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "id": "repeatable",
                    "knowledge_base_id": str(uuid4()),
                    "question": "Where?",
                    "expected_sources": [{"document_name": "guide.md"}],
                    "reference_answer": "In the guide.",
                    "tags": ["single_document_fact"],
                }
            ]
        ),
        encoding="utf-8",
    )
    fixed_result = _result(
        [_retrieved("guide.md")],
        latency_ms=12.0,
        cost=0.01,
        refused=False,
        citation_validity=1.0,
        citation_coverage=1.0,
    )
    runner = FixedQuestionRunner([fixed_result, fixed_result])
    repository = CapturingEvaluationRepository()
    engine = OfflineEvaluationEngine(
        cast(EvaluationQuestionRunner, runner),
        cast(EvaluationResultRepository, repository),
    )

    first_run = engine.run(
        questions_path=questions_path,
        chunk_size=512,
        top_k=5,
        use_rerank=False,
    )
    second_run = engine.run(
        questions_path=questions_path,
        chunk_size=512,
        top_k=5,
        use_rerank=False,
    )

    assert first_run.run_id != second_run.run_id
    assert [call["run_id"] for call in repository.calls] == [
        first_run.run_id,
        second_run.run_id,
    ]
