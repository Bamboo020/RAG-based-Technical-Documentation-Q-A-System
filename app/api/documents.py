"""Document import, status, listing, and deletion routes."""

from __future__ import annotations

from hashlib import sha256
from http import HTTPStatus
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from app.api.dependencies import CurrentUser, DatabaseSession
from app.models import Document
from app.repositories.documents import (
    count_chunks_by_document,
    create_document,
    delete_document,
    find_document_by_hash,
    get_owned_document,
    list_owned_documents,
)
from app.repositories.knowledge_bases import get_owned_knowledge_base
from app.schemas import DocumentResponse, GitHubDocumentCreate
from app.services.document_imports import (
    process_parsed_document,
    process_uploaded_document,
)
from app.services.embeddings import EmbeddingProvider, get_embedding_provider
from app.services.loaders import GitHubReadmeLoader, LoaderError, LoaderFactory


MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
_UPLOAD_TYPES = {
    ".pdf": "pdf",
    ".md": "markdown",
    ".markdown": "markdown",
}

router = APIRouter(prefix="/documents", tags=["documents"])
_DUPLICATE_DETAIL = (
    "Document with the same content already exists in this knowledge base"
)


def get_document_embedding_provider(request: Request) -> EmbeddingProvider:
    """Use the startup-loaded provider, with a lazy fallback for testability."""

    provider = getattr(request.app.state, "embedding_provider", None)
    return provider if provider is not None else get_embedding_provider()


DocumentEmbeddingProvider = Annotated[
    EmbeddingProvider,
    Depends(get_document_embedding_provider),
]


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    background_tasks: BackgroundTasks,
    db: DatabaseSession,
    current_user: CurrentUser,
    provider: DocumentEmbeddingProvider,
    knowledge_base_id: Annotated[UUID, Form()],
    chunk_size: Annotated[int, Form()],
    file: Annotated[UploadFile, File()],
) -> DocumentResponse:
    """Accept a PDF or Markdown upload and index it in the background."""

    _get_owned_knowledge_base_or_404(db, knowledge_base_id, current_user.id)
    _validate_chunk_size(chunk_size)
    filename = _safe_filename(file.filename)
    source_type = _source_type_for_filename(filename)

    try:
        content = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    finally:
        await file.close()

    if len(content) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {MAX_UPLOAD_SIZE_BYTES}-byte upload limit",
        )

    content_hash = sha256(content).hexdigest()
    _reject_duplicate(db, knowledge_base_id, content_hash, chunk_size)
    document = _create_pending_document(
        db,
        user_id=current_user.id,
        knowledge_base_id=knowledge_base_id,
        filename=filename,
        source_type=source_type,
        source_url=None,
        content_hash=content_hash,
        chunk_size=chunk_size,
    )
    response = _document_response(document, chunk_count=0)
    background_tasks.add_task(
        process_uploaded_document,
        _session_factory(db),
        provider,
        document_id=document.id,
        source_type=source_type,
        content=content,
        source_name=filename,
    )
    return response


@router.post(
    "/github",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def import_github_readme(
    payload: GitHubDocumentCreate,
    background_tasks: BackgroundTasks,
    db: DatabaseSession,
    current_user: CurrentUser,
    provider: DocumentEmbeddingProvider,
) -> DocumentResponse:
    """Fetch a public GitHub README and index it in the background."""

    _get_owned_knowledge_base_or_404(
        db,
        payload.knowledge_base_id,
        current_user.id,
    )
    try:
        normalized_repository_url = GitHubReadmeLoader.normalize_repository_url(
            payload.repository_url
        )
    except LoaderError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    try:
        parsed = LoaderFactory.create("github_readme").load(payload.repository_url)
    except LoaderError as exc:
        failed_document = _create_pending_document(
            db,
            user_id=current_user.id,
            knowledge_base_id=payload.knowledge_base_id,
            filename="README.md",
            source_type="github_readme",
            source_url=normalized_repository_url,
            content_hash=sha256(
                f"failed:{normalized_repository_url}".encode("utf-8")
            ).hexdigest(),
            chunk_size=payload.chunk_size,
        )
        failed_document.status = "failed"
        failed_document.error_message = str(exc)
        db.commit()
        db.refresh(failed_document)
        return _document_response(failed_document, chunk_count=0)

    content_hash = sha256(parsed.text.encode("utf-8")).hexdigest()
    _reject_duplicate(
        db,
        payload.knowledge_base_id,
        content_hash,
        payload.chunk_size,
    )
    metadata = parsed.sections[0].metadata if parsed.sections else {}
    normalized_url = metadata.get("repository_url", payload.repository_url)
    document = _create_pending_document(
        db,
        user_id=current_user.id,
        knowledge_base_id=payload.knowledge_base_id,
        filename=parsed.source_name,
        source_type="github_readme",
        source_url=str(normalized_url),
        content_hash=content_hash,
        chunk_size=payload.chunk_size,
    )
    response = _document_response(document, chunk_count=0)
    background_tasks.add_task(
        process_parsed_document,
        _session_factory(db),
        provider,
        document_id=document.id,
        parsed_document=parsed,
    )
    return response


@router.get("", response_model=list[DocumentResponse])
def read_documents(
    db: DatabaseSession,
    current_user: CurrentUser,
    knowledge_base_id: UUID | None = None,
) -> list[DocumentResponse]:
    """List owned documents, optionally restricted to one owned knowledge base."""

    if knowledge_base_id is not None:
        _get_owned_knowledge_base_or_404(
            db,
            knowledge_base_id,
            current_user.id,
        )
    documents = list_owned_documents(
        db,
        user_id=current_user.id,
        knowledge_base_id=knowledge_base_id,
    )
    chunk_counts = count_chunks_by_document(db, [document.id for document in documents])
    return [
        _document_response(
            document,
            chunk_count=chunk_counts.get(document.id, 0),
        )
        for document in documents
    ]


@router.get("/{document_id}", response_model=DocumentResponse)
def read_document(
    document_id: UUID,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> DocumentResponse:
    """Return an owned document and its current processing state."""

    document = _get_owned_document_or_404(db, document_id, current_user.id)
    chunk_counts = count_chunks_by_document(db, [document.id])
    return _document_response(
        document,
        chunk_count=chunk_counts.get(document.id, 0),
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_document(
    document_id: UUID,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> None:
    """Delete an owned document and all of its chunks."""

    delete_document(
        db,
        _get_owned_document_or_404(db, document_id, current_user.id),
    )


def _get_owned_knowledge_base_or_404(
    db: Session,
    knowledge_base_id: UUID,
    user_id: UUID,
) -> None:
    if get_owned_knowledge_base(db, knowledge_base_id, user_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found",
        )


def _document_response(
    document: Document,
    *,
    chunk_count: int,
) -> DocumentResponse:
    """Build document metadata with an API-owned chunk count."""

    return DocumentResponse.model_validate(document).model_copy(
        update={"chunk_count": chunk_count}
    )


def _get_owned_document_or_404(
    db: Session,
    document_id: UUID,
    user_id: UUID,
) -> Document:
    document = get_owned_document(db, document_id, user_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    return document


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename",
        )
    safe_name = filename.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not safe_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename",
        )
    if len(safe_name) > 512:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded filename is too long",
        )
    return safe_name


def _source_type_for_filename(filename: str) -> str:
    try:
        return _UPLOAD_TYPES[Path(filename).suffix.lower()]
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only .pdf, .md, and .markdown files are supported",
        ) from exc


def _validate_chunk_size(chunk_size: int) -> None:
    if chunk_size not in {256, 512, 1024}:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail="chunk_size must be one of: 256, 512, 1024",
        )


def _reject_duplicate(
    db: Session,
    knowledge_base_id: UUID,
    content_hash: str,
    chunk_size: int,
) -> None:
    existing = find_document_by_hash(
        db,
        knowledge_base_id=knowledge_base_id,
        content_hash=content_hash,
        chunk_size=chunk_size,
    )
    if existing is not None and existing.status == "failed":
        delete_document(db, existing)
        return
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_DUPLICATE_DETAIL,
        )


def _create_pending_document(db: Session, **values: object) -> Document:
    try:
        return create_document(db, **values)  # type: ignore[arg-type]
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=_DUPLICATE_DETAIL,
        ) from exc


def _session_factory(db: Session) -> sessionmaker[Session]:
    return sessionmaker(bind=db.get_bind(), expire_on_commit=False)


__all__ = ["get_document_embedding_provider", "router"]
