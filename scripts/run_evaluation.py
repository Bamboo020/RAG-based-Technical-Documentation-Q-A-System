"""Run a questions dataset through the full RAG pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_engine
from app.repositories.chunks import ChunkRepository
from app.repositories.evaluation_results import EvaluationResultRepository
from app.repositories.qa_logs import QALogRepository
from app.services.embeddings import get_embedding_provider
from app.services.evaluation import (
    DatabaseEvaluationQuestionRunner,
    OfflineEvaluationEngine,
)
from app.services.generation import get_chat_provider
from app.services.qa import QAQueryService
from app.services.reranking import get_reranker


def main(argv: list[str] | None = None) -> int:
    """Run synchronously and print the persisted aggregate snapshot."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions_path", type=Path)
    parser.add_argument(
        "--chunk-size",
        type=int,
        choices=(256, 512, 1024),
        required=True,
    )
    parser.add_argument("--top-k", type=int, required=True)
    parser.add_argument("--use-rerank", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")

    embedding_provider = get_embedding_provider()
    with Session(get_engine()) as db:
        qa_service = QAQueryService(
            embedding_provider=embedding_provider,
            chunk_repository=ChunkRepository(
                db,
                embedding_dimension=embedding_provider.dimension,
            ),
            chat_provider=get_chat_provider(),
            qa_log_repository=QALogRepository(db),
            reranker=get_reranker() if args.use_rerank else None,
            input_cost_per_1m=settings.model_input_cost_per_1m,
            output_cost_per_1m=settings.model_output_cost_per_1m,
        )
        engine = OfflineEvaluationEngine(
            DatabaseEvaluationQuestionRunner(db, qa_service),
            EvaluationResultRepository(db),
        )
        run = engine.run(
            questions_path=args.questions_path,
            chunk_size=args.chunk_size,
            top_k=args.top_k,
            use_rerank=args.use_rerank,
        )

    print(
        json.dumps(
            {
                "run_id": str(run.run_id),
                "configuration": run.configuration,
                "metrics": run.metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
