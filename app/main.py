"""FastAPI application entry point."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import RedirectResponse

from app.api.documents import router as documents_router
from app.api.experiments import router as experiments_router
from app.api.knowledge_bases import router as knowledge_bases_router
from app.api.qa import router as qa_router
from app.api.retrieval import router as retrieval_router
from app.api.users import router as users_router
from app.config import settings
from app.database import get_engine
from app.schemas import HealthResponse, ReadinessResponse
from app.services.embeddings import get_embedding_provider, validate_embedding_setup
from app.services.operations import (
    database_readiness_checks,
    fail_interrupted_document_imports,
)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Validate configured embedding infrastructure before serving requests."""

    if settings.embedding_model and settings.database_url:
        engine = get_engine()
        database_readiness_checks(engine)
        fail_interrupted_document_imports(engine)
        provider = get_embedding_provider(settings.embedding_model)
        validate_embedding_setup(
            engine,
            provider,
            configured_dimension=settings.embedding_dimension,
        )
        application.state.embedding_provider = provider
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
API_V1_PREFIX = "/api/v1"

app.include_router(users_router, prefix=API_V1_PREFIX)
app.include_router(knowledge_bases_router, prefix=API_V1_PREFIX)
app.include_router(documents_router, prefix=API_V1_PREFIX)
app.include_router(retrieval_router, prefix=API_V1_PREFIX)
app.include_router(qa_router, prefix=API_V1_PREFIX)
app.include_router(experiments_router, prefix=API_V1_PREFIX)


@app.get("/", include_in_schema=False)
def api_documentation() -> RedirectResponse:
    """Send browser visits at the API root to the interactive documentation."""

    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return the backend process health status."""

    return HealthResponse(status="ok")


@app.get("/ready", response_model=ReadinessResponse)
def ready(request: Request) -> ReadinessResponse:
    """Report readiness only when the database, migration, and model are usable."""

    try:
        checks = database_readiness_checks(get_engine())
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database or migration is not ready",
        ) from exc
    if settings.embedding_model:
        if getattr(request.app.state, "embedding_provider", None) is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Embedding model is not ready",
            )
        checks["embedding"] = "ok"
    return ReadinessResponse(status="ready", checks=checks)
