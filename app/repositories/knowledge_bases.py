"""Ownership-scoped persistence operations for knowledge bases."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import KnowledgeBase


def create_knowledge_base(
    db: Session,
    *,
    user_id: UUID,
    name: str,
    description: str | None,
) -> KnowledgeBase:
    """Create a knowledge base owned by ``user_id``."""

    knowledge_base = KnowledgeBase(
        user_id=user_id,
        name=name,
        description=description,
    )
    db.add(knowledge_base)
    db.commit()
    db.refresh(knowledge_base)
    return knowledge_base


def list_knowledge_bases(db: Session, user_id: UUID) -> list[KnowledgeBase]:
    """List only knowledge bases owned by ``user_id``."""

    statement = (
        select(KnowledgeBase)
        .where(KnowledgeBase.user_id == user_id)
        .order_by(KnowledgeBase.created_at, KnowledgeBase.id)
    )
    return list(db.scalars(statement))


def get_owned_knowledge_base(
    db: Session, knowledge_base_id: UUID, user_id: UUID
) -> KnowledgeBase | None:
    """Return a knowledge base only when it belongs to ``user_id``."""

    return db.scalar(
        select(KnowledgeBase).where(
            KnowledgeBase.id == knowledge_base_id,
            KnowledgeBase.user_id == user_id,
        )
    )


def delete_knowledge_base(db: Session, knowledge_base: KnowledgeBase) -> None:
    """Delete a knowledge base; foreign keys cascade to its owned records."""

    db.delete(knowledge_base)
    db.commit()
