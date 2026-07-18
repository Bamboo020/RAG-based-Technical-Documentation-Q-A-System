"""Simplified user management routes."""

from uuid import UUID

from fastapi import APIRouter, HTTPException, status

from app.api.dependencies import DatabaseSession
from app.repositories.users import get_or_create_user, get_user
from app.schemas import UserCreate, UserResponse


router = APIRouter(prefix="/api/users", tags=["users"])


@router.post("", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreate, db: DatabaseSession) -> UserResponse:
    """Create a user or return the existing user with the same username."""

    return UserResponse.model_validate(get_or_create_user(db, payload.username))


@router.get("/{user_id}", response_model=UserResponse)
def read_user(user_id: UUID, db: DatabaseSession) -> UserResponse:
    """Return a simplified user by ID."""

    user = get_user(db, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return UserResponse.model_validate(user)
