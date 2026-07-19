"""Authenticated experiment-matrix API for offline RAG evaluation."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, status
from sqlalchemy import select

from app.api.dependencies import CurrentUser, DatabaseSession
from app.api.qa import get_qa_chat_provider, get_qa_embedding_provider, get_qa_reranker
from app.config import settings
from app.models import EvaluationResult, KnowledgeBase
from app.repositories.chunks import ChunkRepository
from app.repositories.evaluation_results import EvaluationResultRepository
from app.repositories.qa_logs import QALogRepository
from app.schemas import ExperimentRunRequest, ExperimentRunResponse
from app.services.evaluation import (
    DatabaseEvaluationQuestionRunner,
    LLMAnswerQualityJudge,
    OfflineEvaluationEngine,
    load_evaluation_cases,
)
from app.services.experiments import (
    ExperimentConfiguration,
    ExperimentMatrixService,
    MissingChunkIndexesError,
    full_experiment_matrix,
)
from app.services.qa import QAQueryService
from app.services.generation import get_chat_provider


router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("", response_model=ExperimentRunResponse, status_code=status.HTTP_201_CREATED)
def run_experiment(
    payload: ExperimentRunRequest,
    request: Request,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> ExperimentRunResponse:
    """Synchronously run one configuration or all 18, saving each step."""

    questions_path = Path(settings.evaluation_dataset_path)
    try:
        cases = load_evaluation_cases(questions_path)
    except (OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Evaluation dataset is invalid: {exc}",
        ) from exc

    knowledge_base_ids = set(case.knowledge_base_id for case in cases)
    owned_ids = set(
        db.scalars(
            select(KnowledgeBase.id).where(
                KnowledgeBase.id.in_(knowledge_base_ids),
                KnowledgeBase.user_id == current_user.id,
            )
        )
    )
    if owned_ids != knowledge_base_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=(
                "The evaluation dataset references a knowledge base that does not "
                "exist or is not owned by the current user"
            ),
        )

    configurations = _requested_configurations(payload)
    embedding_provider = get_qa_embedding_provider(request)
    use_any_rerank = any(item.use_rerank for item in configurations)
    chunk_repository = ChunkRepository(
        db,
        embedding_dimension=embedding_provider.dimension,
    )
    chat_provider = get_qa_chat_provider(request)
    qa_service = QAQueryService(
        embedding_provider=embedding_provider,
        chunk_repository=chunk_repository,
        chat_provider=chat_provider,
        qa_log_repository=QALogRepository(db),
        reranker=get_qa_reranker(request) if use_any_rerank else None,
        input_cost_per_1m=settings.model_input_cost_per_1m,
        output_cost_per_1m=settings.model_output_cost_per_1m,
    )
    repository = EvaluationResultRepository(db)
    answer_quality_judge = None
    if settings.evaluation_judge_enabled:
        judge_model = settings.evaluation_judge_model or settings.chat_model
        judge_provider = (
            chat_provider
            if judge_model == settings.chat_model
            else get_chat_provider(model=judge_model)
        )
        answer_quality_judge = LLMAnswerQualityJudge(
            judge_provider,
            model_name=judge_model,
        )
    service = ExperimentMatrixService(
        evaluation_engine=OfflineEvaluationEngine(
            DatabaseEvaluationQuestionRunner(db, qa_service),
            repository,
            answer_quality_judge,
        ),
        result_repository=repository,
        index_checker=chunk_repository,
    )
    try:
        matrix_run_id = service.run(
            user_id=current_user.id,
            questions_path=questions_path,
            configurations=configurations,
        )
    except MissingChunkIndexesError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    result = repository.get_owned_matrix(
        run_id=matrix_run_id,
        user_id=current_user.id,
    )
    if result is None:  # pragma: no cover - defensive persistence invariant
        raise RuntimeError("Persisted experiment matrix could not be reloaded")
    return _response(result)


@router.get("", response_model=list[ExperimentRunResponse])
def list_experiments(
    db: DatabaseSession,
    current_user: CurrentUser,
) -> list[ExperimentRunResponse]:
    """List persisted experiment matrices owned by the current user."""

    return [
        _response(result)
        for result in EvaluationResultRepository(db).list_owned_matrices(
            current_user.id
        )
    ]


@router.get("/{run_id}", response_model=ExperimentRunResponse)
def get_experiment(
    run_id: UUID,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> ExperimentRunResponse:
    """Return one owned matrix progress/result snapshot."""

    result = EvaluationResultRepository(db).get_owned_matrix(
        run_id=run_id,
        user_id=current_user.id,
    )
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Experiment run not found",
        )
    return _response(result)


def _requested_configurations(
    payload: ExperimentRunRequest,
) -> list[ExperimentConfiguration]:
    if payload.run_all:
        return full_experiment_matrix()
    assert payload.chunk_size is not None
    assert payload.top_k is not None
    assert payload.use_rerank is not None
    return [
        ExperimentConfiguration(
            chunk_size=payload.chunk_size,
            top_k=payload.top_k,
            use_rerank=payload.use_rerank,
        )
    ]


def _response(result: EvaluationResult) -> ExperimentRunResponse:
    return ExperimentRunResponse.model_validate(
        {
            "run_id": result.run_id,
            "created_at": result.created_at,
            **result.metrics,
        }
    )


__all__ = ["router"]
