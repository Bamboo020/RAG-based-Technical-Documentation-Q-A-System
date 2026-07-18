"""Ownership-isolated knowledge base management routes."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, status
from sqlalchemy.exc import IntegrityError

from app.api.dependencies import CurrentUser, DatabaseSession
from app.repositories.knowledge_bases import (
    create_knowledge_base,
    delete_knowledge_base,
    get_owned_knowledge_base,
    list_knowledge_bases,
)
from app.schemas import KnowledgeBaseCreate, KnowledgeBaseResponse


router = APIRouter(prefix="/api/knowledge-bases", tags=["knowledge-bases"])


@router.post("", response_model=KnowledgeBaseResponse, status_code=status.HTTP_201_CREATED)
def create_user_knowledge_base(
    payload: KnowledgeBaseCreate,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> KnowledgeBaseResponse:
    """Create a knowledge base owned by the authenticated user."""

    try:
        knowledge_base = create_knowledge_base(
            db,
            user_id=current_user.id,
            name=payload.name,
            description=payload.description,
        )
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Knowledge base name already exists for this user",
        ) from exc
    return KnowledgeBaseResponse.model_validate(knowledge_base)


@router.get("", response_model=list[KnowledgeBaseResponse])
def read_knowledge_bases(
    db: DatabaseSession,
    current_user: CurrentUser,
) -> list[KnowledgeBaseResponse]:
    """List the authenticated user's knowledge bases."""

    return [
        KnowledgeBaseResponse.model_validate(knowledge_base)
        for knowledge_base in list_knowledge_bases(db, current_user.id)
    ]


def _get_or_404(
    db: DatabaseSession,
    knowledge_base_id: UUID,
    current_user: CurrentUser,
):
    knowledge_base = get_owned_knowledge_base(db, knowledge_base_id, current_user.id)
    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found",
        )
    return knowledge_base


@router.get("/{knowledge_base_id}", response_model=KnowledgeBaseResponse)
def read_knowledge_base(
    knowledge_base_id: UUID,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> KnowledgeBaseResponse:
    """Return an owned knowledge base without revealing other users' records."""

    return KnowledgeBaseResponse.model_validate(
        _get_or_404(db, knowledge_base_id, current_user)
    )


@router.delete("/{knowledge_base_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_knowledge_base(
    knowledge_base_id: UUID,
    db: DatabaseSession,
    current_user: CurrentUser,
) -> None:
    """Delete an owned knowledge base and its cascaded data."""

    delete_knowledge_base(db, _get_or_404(db, knowledge_base_id, current_user))
