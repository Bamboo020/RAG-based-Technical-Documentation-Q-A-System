"""Public API schemas."""

from datetime import datetime
from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class HealthResponse(BaseModel):
    """Response returned by the health endpoint."""

    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    """Response returned when all serving dependencies are ready."""

    status: Literal["ready"]
    checks: dict[str, str]


class UserCreate(BaseModel):
    """Payload used to create or retrieve a simplified user."""

    username: str = Field(min_length=1, max_length=255)

    @field_validator("username")
    @classmethod
    def username_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("username must not be blank")
        return value


class UserResponse(BaseModel):
    """Public representation of a simplified user."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    username: str
    created_at: datetime


class KnowledgeBaseCreate(BaseModel):
    """Payload used to create a knowledge base for the current user."""

    name: str = Field(min_length=1, max_length=255)
    description: str | None = None

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("name must not be blank")
        return value


class KnowledgeBaseResponse(BaseModel):
    """Public representation of a user-owned knowledge base."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    user_id: UUID
    name: str
    description: str | None
    created_at: datetime


DocumentStatus = Literal["pending", "processing", "ready", "failed"]
DocumentSourceType = Literal["pdf", "markdown", "github_readme"]
ChunkSize = Literal[256, 512, 1024]


class GitHubDocumentCreate(BaseModel):
    """Payload used to import a public repository README."""

    knowledge_base_id: UUID
    repository_url: str = Field(min_length=1, max_length=2048)
    chunk_size: ChunkSize = 512

    @field_validator("repository_url")
    @classmethod
    def repository_url_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("repository_url must not be blank")
        return value


class DocumentResponse(BaseModel):
    """Public document metadata and processing state."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    knowledge_base_id: UUID
    filename: str
    source_type: DocumentSourceType
    source_url: str | None
    content_hash: str
    chunk_size: ChunkSize
    status: DocumentStatus
    error_message: str | None
    chunk_count: int = Field(default=0, ge=0)
    created_at: datetime


class RetrievalRequest(BaseModel):
    """Vector retrieval input for a selected knowledge base."""

    query: str = Field(min_length=1)
    candidate_k: int = Field(default=20, ge=1, le=100)
    final_k: int = Field(default=5, ge=1, le=100)
    rerank: bool = False

    @model_validator(mode="after")
    def final_k_must_not_exceed_candidate_k(self) -> Self:
        if self.final_k > self.candidate_k:
            raise ValueError("final_k must not exceed candidate_k")
        return self

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value


class RetrievalResultResponse(BaseModel):
    """A vector-retrieved document chunk with an optional rerank score."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: UUID
    document_id: UUID
    content: str
    page_number: int | None
    heading: str | None
    vector_score: float
    rerank_score: float | None = None


class QAQueryRequest(BaseModel):
    """Input for one end-to-end question-answer request."""

    knowledge_base_id: UUID
    question: str = Field(min_length=1)
    candidate_k: int = Field(default=20, ge=1, le=100)
    final_k: int = Field(default=5, ge=1, le=100)
    use_rerank: bool = False

    @model_validator(mode="after")
    def final_k_must_not_exceed_candidate_k(self) -> Self:
        if self.final_k > self.candidate_k:
            raise ValueError("final_k must not exceed candidate_k")
        return self

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class QAMetricsResponse(BaseModel):
    """Measured stage latency, token usage, and configured estimated cost."""

    embedding_ms: float = Field(ge=0.0)
    retrieval_ms: float = Field(ge=0.0)
    rerank_ms: float = Field(ge=0.0)
    generation_ms: float = Field(ge=0.0)
    total_ms: float = Field(ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    estimated_cost: float | None = Field(default=None, ge=0.0)


class CitationResponse(BaseModel):
    """A validated quote enriched with backend-owned source metadata."""

    chunk_id: UUID
    quote: str
    document_name: str | None
    page_number: int | None
    heading: str | None


class QAQueryResponse(BaseModel):
    """Grounded answer, evidence, retrieval snapshot, and request metrics."""

    answer: str
    citations: list[CitationResponse]
    insufficient_context: bool
    retrieval_results: list[RetrievalResultResponse]
    metrics: QAMetricsResponse


ExperimentTopK = Literal[3, 5, 10]
ExperimentStatus = Literal["pending", "running", "completed", "partial", "failed"]


class ExperimentRunRequest(BaseModel):
    """Select one supported configuration or the complete T16 matrix."""

    run_all: bool = False
    chunk_size: ChunkSize | None = None
    top_k: ExperimentTopK | None = None
    use_rerank: bool | None = None

    @model_validator(mode="after")
    def selected_configuration_must_be_complete(self) -> Self:
        selected = (self.chunk_size, self.top_k, self.use_rerank)
        if not self.run_all and any(value is None for value in selected):
            raise ValueError(
                "chunk_size, top_k, and use_rerank are required when run_all is false"
            )
        return self


class ExperimentConfigurationResponse(BaseModel):
    """One point in the supported experiment matrix."""

    chunk_size: ChunkSize
    top_k: ExperimentTopK
    use_rerank: bool


class ExperimentResultResponse(ExperimentConfigurationResponse):
    """Comparison metrics for one completed configuration."""

    run_id: UUID
    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    average_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    average_cost: float | None = Field(default=None, ge=0.0)
    answer_quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    quality_score: float = Field(ge=0.0, le=1.0)


class ExperimentErrorResponse(BaseModel):
    """A failed matrix configuration and its readable reason."""

    configuration: ExperimentConfigurationResponse
    message: str


class ExperimentRecommendationResponse(ExperimentConfigurationResponse):
    """Quality-first recommendation derived from completed results."""

    quality_score: float = Field(ge=0.0, le=1.0)
    average_cost: float | None = Field(default=None, ge=0.0)
    average_latency_ms: float = Field(ge=0.0)
    reason: str


class ExperimentRunResponse(BaseModel):
    """Persisted matrix progress and result snapshot."""

    run_id: UUID
    status: ExperimentStatus
    total_count: int = Field(ge=1, le=18)
    completed_count: int = Field(ge=0, le=18)
    failed_count: int = Field(ge=0, le=18)
    current_configuration: ExperimentConfigurationResponse | None = None
    results: list[ExperimentResultResponse]
    errors: list[ExperimentErrorResponse]
    recommendation: ExperimentRecommendationResponse | None = None
    created_at: datetime
