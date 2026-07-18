"""Business service package."""

from app.services.chunking import (
    ChunkingConfig,
    SUPPORTED_CHUNK_CONFIGS,
    StructureAwareTextSplitter,
    TextChunk,
    chunk_document,
)
from app.services.chunk_embeddings import ChunkEmbeddingService
from app.services.embeddings import (
    EmbeddingDimensionError,
    EmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    get_embedding_provider,
)
from app.services.evaluation import (
    DatabaseEvaluationQuestionRunner,
    EvaluationCase,
    EvaluationRun,
    ExpectedSource,
    OfflineEvaluationEngine,
    calculate_metrics,
    load_evaluation_cases,
)
from app.services.generation import (
    AnswerGenerationResult,
    AnswerGenerationService,
    ChatProvider,
    Citation,
    Claim,
    GeneratedAnswer,
    OpenAICompatibleChatProvider,
    StructuredChatResult,
    TokenUsage,
    get_chat_provider,
)
from app.services.loaders import (
    GitHubReadmeLoader,
    LoaderError,
    LoaderFactory,
    MarkdownLoader,
    PDFLoader,
    ParsedDocument,
    ParsedSection,
)
from app.services.retrieval import VectorRetrievalService
from app.services.qa import QAMetrics, QAQueryResult, QAQueryService
from app.services.reranking import (
    CrossEncoderReranker,
    Reranker,
    get_reranker,
)

__all__ = [
    "AnswerGenerationResult",
    "AnswerGenerationService",
    "ChunkingConfig",
    "ChunkEmbeddingService",
    "ChatProvider",
    "Citation",
    "Claim",
    "CrossEncoderReranker",
    "DatabaseEvaluationQuestionRunner",
    "EmbeddingDimensionError",
    "EmbeddingProvider",
    "EvaluationCase",
    "EvaluationRun",
    "ExpectedSource",
    "GeneratedAnswer",
    "GitHubReadmeLoader",
    "LoaderError",
    "LoaderFactory",
    "MarkdownLoader",
    "PDFLoader",
    "ParsedDocument",
    "ParsedSection",
    "QAMetrics",
    "QAQueryResult",
    "QAQueryService",
    "Reranker",
    "SUPPORTED_CHUNK_CONFIGS",
    "StructureAwareTextSplitter",
    "SentenceTransformerEmbeddingProvider",
    "TextChunk",
    "StructuredChatResult",
    "TokenUsage",
    "VectorRetrievalService",
    "chunk_document",
    "get_embedding_provider",
    "get_chat_provider",
    "get_reranker",
    "OpenAICompatibleChatProvider",
    "OfflineEvaluationEngine",
    "calculate_metrics",
    "load_evaluation_cases",
]
