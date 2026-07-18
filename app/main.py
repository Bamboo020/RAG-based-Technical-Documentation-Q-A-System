"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.documents import router as documents_router
from app.api.experiments import router as experiments_router
from app.api.knowledge_bases import router as knowledge_bases_router
from app.api.qa import router as qa_router
from app.api.retrieval import router as retrieval_router
from app.api.users import router as users_router
from app.config import settings
from app.database import get_engine
from app.schemas import HealthResponse
from app.services.embeddings import get_embedding_provider, validate_embedding_setup


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Validate configured embedding infrastructure before serving requests."""

    if settings.embedding_model and settings.database_url:
        provider = get_embedding_provider(settings.embedding_model)
        validate_embedding_setup(
            get_engine(),
            provider,
            configured_dimension=settings.embedding_dimension,
        )
        application.state.embedding_provider = provider
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(users_router)
app.include_router(knowledge_bases_router)
app.include_router(documents_router)
app.include_router(retrieval_router)
app.include_router(qa_router)
app.include_router(experiments_router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return the backend process health status."""

    return HealthResponse(status="ok")
