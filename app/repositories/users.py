"""Persistence operations for simplified users."""

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import User


def get_user(db: Session, user_id: UUID) -> User | None:
    """Return a user by primary key."""

    return db.get(User, user_id)


def get_or_create_user(db: Session, username: str) -> User:
    """Return the named user, creating it when it does not exist."""

    existing = db.scalar(select(User).where(User.username == username))
    if existing is not None:
        return existing

    user = User(username=username)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user
