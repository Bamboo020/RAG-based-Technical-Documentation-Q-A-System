"""Create a reproducible evaluation knowledge base and its three indexes."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from app.database import get_engine
from app.models import Document, KnowledgeBase
from app.repositories.documents import create_document, find_document_by_hash
from app.repositories.knowledge_bases import create_knowledge_base
from app.repositories.users import get_or_create_user
from app.services.document_imports import process_uploaded_document
from app.services.embeddings import EmbeddingProvider, get_embedding_provider


DEFAULT_DOCUMENTS = (Path("README.md"), Path("docs/PROJECT_SPEC.md"))
DEFAULT_CHUNK_SIZES = (256, 512, 1024)


def rewrite_dataset_knowledge_base_id(
    data: object,
    knowledge_base_id: str,
) -> list[dict[str, Any]]:
    """Return a dataset copy targeting the bootstrapped knowledge base."""

    if not isinstance(data, list) or not data:
        raise ValueError("Evaluation dataset must be a non-empty array")
    rewritten: list[dict[str, Any]] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Evaluation case {index} must be an object")
        rewritten.append({**item, "knowledge_base_id": knowledge_base_id})
    return rewritten


def _get_or_create_knowledge_base(
    db: Session,
    *,
    user_id: Any,
    name: str,
) -> KnowledgeBase:
    existing = db.scalar(
        select(KnowledgeBase).where(
            KnowledgeBase.user_id == user_id,
            KnowledgeBase.name == name,
        )
    )
    if existing is not None:
        return existing
    return create_knowledge_base(
        db,
        user_id=user_id,
        name=name,
        description="Reproducible offline evaluation knowledge base",
    )


def _ensure_index(
    db: Session,
    *,
    provider: EmbeddingProvider,
    session_factory: sessionmaker[Session],
    user_id: Any,
    knowledge_base_id: Any,
    document_path: Path,
    chunk_size: int,
) -> Document:
    try:
        content = document_path.read_bytes()
    except OSError as exc:
        raise RuntimeError(f"Could not read evaluation document {document_path}") from exc
    content_hash = sha256(content).hexdigest()
    existing = find_document_by_hash(
        db,
        knowledge_base_id=knowledge_base_id,
        content_hash=content_hash,
        chunk_size=chunk_size,
    )
    if existing is not None:
        if existing.status != "ready":
            raise RuntimeError(
                f"Existing evaluation document {existing.id} is {existing.status}; "
                "delete it before retrying the bootstrap"
            )
        return existing

    document = create_document(
        db,
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        filename=document_path.name,
        source_type="markdown",
        source_url=None,
        content_hash=content_hash,
        chunk_size=chunk_size,
    )
    process_uploaded_document(
        session_factory,
        provider,
        document_id=document.id,
        source_type="markdown",
        content=content,
        source_name=document_path.name,
    )
    db.expire_all()
    completed = db.get(Document, document.id)
    if completed is None or completed.status != "ready":
        message = completed.error_message if completed is not None else "missing record"
        raise RuntimeError(
            f"Failed to index {document_path} at chunk_size={chunk_size}: {message}"
        )
    return completed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", default="evaluation-runner")
    parser.add_argument("--knowledge-base-name", default="RAG evaluation")
    parser.add_argument(
        "--dataset-template",
        type=Path,
        default=Path("eval_data/questions.json"),
    )
    parser.add_argument(
        "--dataset-output",
        type=Path,
        default=Path("eval_data/questions.local.json"),
    )
    parser.add_argument(
        "--documents",
        type=Path,
        nargs="+",
        default=list(DEFAULT_DOCUMENTS),
    )
    args = parser.parse_args(argv)

    engine = get_engine()
    provider = get_embedding_provider()
    session_factory = sessionmaker(bind=engine, expire_on_commit=False)
    with Session(engine) as db:
        user = get_or_create_user(db, args.username)
        user_id = user.id
        knowledge_base = _get_or_create_knowledge_base(
            db,
            user_id=user_id,
            name=args.knowledge_base_name,
        )
        knowledge_base_id = knowledge_base.id
        for document_path in args.documents:
            for chunk_size in DEFAULT_CHUNK_SIZES:
                _ensure_index(
                    db,
                    provider=provider,
                    session_factory=session_factory,
                    user_id=user_id,
                    knowledge_base_id=knowledge_base_id,
                    document_path=document_path,
                    chunk_size=chunk_size,
                )

        try:
            template_data = json.loads(
                args.dataset_template.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError("Could not read the evaluation dataset template") from exc
        rewritten = rewrite_dataset_knowledge_base_id(
            template_data,
            str(knowledge_base_id),
        )
        args.dataset_output.parent.mkdir(parents=True, exist_ok=True)
        args.dataset_output.write_text(
            json.dumps(rewritten, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"Evaluation user id: {user_id}")
    print(f"Evaluation knowledge base id: {knowledge_base_id}")
    print(f"Dataset written to: {args.dataset_output}")
    print(
        "Set EVALUATION_DATASET_PATH="
        f"{args.dataset_output.as_posix()} before running evaluations."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
