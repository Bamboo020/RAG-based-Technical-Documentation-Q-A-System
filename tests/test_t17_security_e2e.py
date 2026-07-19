"""T17 security regressions and a minimal end-to-end RAG workflow."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
import json
import math
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import Engine, create_engine, event, func, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import documents as documents_api
from app.api import qa as qa_api
from app.api import retrieval as retrieval_api
from app.database import Base, get_db
from app.main import app
from app.models import Chunk, Document, KnowledgeBase, QALog, User
from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.services.embeddings import EmbeddingDimensionError
from app.services.evaluation import EvaluationCase, calculate_metrics
from app.services.generation import (
    REFUSAL_ANSWER,
    StructuredChatResult,
    TokenUsage,
)
from app.services.qa import QAMetrics, QAQueryResult
from app.services.retrieval import VectorRetrievalService


@compiles(JSONB, "sqlite")
def compile_jsonb_for_sqlite(
    _type: JSONB,
    _compiler: object,
    **_kwargs: object,
) -> str:
    """Use SQLite JSON storage for the isolated T17 database."""

    return "JSON"


T17_TABLES = [
    User.__table__,
    KnowledgeBase.__table__,
    Document.__table__,
    Chunk.__table__,
    QALog.__table__,
]
MARKDOWN = b"# Migrations\n\nApply database migrations with alembic upgrade head."


class WordTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[str]:
        return text.split()


class DeterministicEmbeddingProvider:
    """Create stable vectors without loading an external embedding model."""

    dimension = 3
    tokenizer = WordTokenizer()

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)
        self.calls.append(values)
        return [self._embed(text) for text in values]

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = text.lower()
        return [
            float("alembic" in normalized or "migration" in normalized),
            float("database" in normalized),
            1.0,
        ]


class RecordingChatProvider:
    """Build a grounded response from the actual chunk IDs in the prompt."""

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []
        self.fabricate_citation = False

    def generate_structured(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> Mapping[str, Any]:
        return self.generate_structured_with_usage(messages).payload

    def generate_structured_with_usage(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> StructuredChatResult:
        copied_messages = [dict(message) for message in messages]
        self.calls.append(copied_messages)
        prompt = json.loads(copied_messages[1]["content"])
        chunk = prompt["retrieved_chunks"][0]
        valid_id = chunk["chunk_id"]
        claims = [
            {
                "text": "Alembic applies the database migrations.",
                "citation_chunk_ids": [valid_id],
            }
        ]
        citations = [
            {"chunk_id": valid_id, "quote": "alembic upgrade head"}
        ]
        if self.fabricate_citation:
            fabricated_id = str(uuid4())
            claims.append(
                {
                    "text": "A fabricated deployment step is required.",
                    "citation_chunk_ids": [fabricated_id],
                }
            )
            citations.append(
                {
                    "chunk_id": fabricated_id,
                    "quote": "fabricated deployment step",
                }
            )
        return StructuredChatResult(
            payload={
                "answer": "Run alembic upgrade head.",
                "claims": claims,
                "citations": citations,
                "insufficient_context": False,
            },
            usage=TokenUsage(input_tokens=20, output_tokens=8),
        )


class RecordingReranker:
    def __init__(self) -> None:
        self.calls: list[tuple[str, list[str]]] = []

    def score_batch(self, query: str, chunks: Sequence[str]) -> list[float]:
        values = list(chunks)
        self.calls.append((query, values))
        return [0.75 - index / 100 for index in range(len(values))]


@pytest.fixture()
def t17_database() -> Generator[Engine, None, None]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine, tables=T17_TABLES)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine, tables=reversed(T17_TABLES))
        engine.dispose()


@pytest.fixture()
def t17_client(
    t17_database: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[
    tuple[TestClient, DeterministicEmbeddingProvider, RecordingChatProvider],
    None,
    None,
]:
    def override_get_db() -> Generator[Session, None, None]:
        with Session(t17_database) as session:
            yield session

    embedding_provider = DeterministicEmbeddingProvider()
    chat_provider = RecordingChatProvider()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[
        documents_api.get_document_embedding_provider
    ] = lambda: embedding_provider
    app.dependency_overrides[
        retrieval_api.get_retrieval_embedding_provider
    ] = lambda: embedding_provider
    app.dependency_overrides[
        qa_api.get_qa_embedding_provider
    ] = lambda: embedding_provider
    app.dependency_overrides[qa_api.get_qa_chat_provider] = lambda: chat_provider
    monkeypatch.setattr(ChunkRepository, "search_similar", _sqlite_search_similar)
    try:
        with TestClient(app) as client:
            yield client, embedding_provider, chat_provider
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(
            documents_api.get_document_embedding_provider,
            None,
        )
        app.dependency_overrides.pop(
            retrieval_api.get_retrieval_embedding_provider,
            None,
        )
        app.dependency_overrides.pop(qa_api.get_qa_embedding_provider, None)
        app.dependency_overrides.pop(qa_api.get_qa_chat_provider, None)


def _sqlite_search_similar(
    repository: ChunkRepository,
    *,
    user_id: UUID,
    knowledge_base_id: UUID,
    query_embedding: Sequence[float],
    candidate_k: int = 20,
    chunk_size: int | None = None,
) -> list[VectorSearchResult]:
    """Mirror pgvector cosine search for the SQLite-only T17 tests."""

    vector = [float(value) for value in query_embedding]
    if len(vector) != repository.embedding_dimension:
        raise ValueError(
            f"Query embedding has dimension {len(vector)}; "
            f"expected {repository.embedding_dimension}"
        )
    statement = (
        select(Chunk, Document.filename)
        .join(Document, Document.id == Chunk.document_id)
        .where(
            Chunk.user_id == user_id,
            Chunk.knowledge_base_id == knowledge_base_id,
        )
    )
    if chunk_size is not None:
        statement = statement.where(Chunk.chunk_size == chunk_size)
    results = [
        VectorSearchResult(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            content=chunk.content,
            page_number=chunk.page_number,
            heading=chunk.heading,
            vector_score=_cosine_similarity(vector, chunk.embedding),
            document_name=filename,
        )
        for chunk, filename in repository.db.execute(statement)
    ]
    return sorted(
        results,
        key=lambda result: (-result.vector_score, str(result.chunk_id)),
    )[:candidate_k]


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return numerator / (left_norm * right_norm)


def _create_user(client: TestClient, username: str) -> dict[str, Any]:
    response = client.post("/api/v1/users", json={"username": username})
    assert response.status_code == 201
    return response.json()


def _create_knowledge_base(
    client: TestClient,
    user: Mapping[str, Any],
    name: str,
) -> dict[str, Any]:
    response = client.post(
        "/api/v1/knowledge-bases",
        headers={"X-User-ID": user["id"]},
        json={"name": name},
    )
    assert response.status_code == 201
    return response.json()


def _upload_markdown(
    client: TestClient,
    user: Mapping[str, Any],
    knowledge_base: Mapping[str, Any],
    *,
    content: bytes = MARKDOWN,
    filename: str = "guide.md",
) -> Any:
    return client.post(
        "/api/v1/documents/upload",
        headers={"X-User-ID": user["id"]},
        data={
            "knowledge_base_id": knowledge_base["id"],
            "chunk_size": "256",
        },
        files={"file": (filename, content, "text/markdown")},
    )


def test_user_cannot_access_or_retrieve_another_users_knowledge_base(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
) -> None:
    client, embedding_provider, _chat_provider = t17_client
    owner = _create_user(client, "t17-private-owner")
    attacker = _create_user(client, "t17-private-attacker")
    knowledge_base = _create_knowledge_base(client, owner, "Private docs")
    uploaded = _upload_markdown(client, owner, knowledge_base)
    assert uploaded.status_code == 202
    calls_before_attack = len(embedding_provider.calls)

    read_response = client.get(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}",
        headers={"X-User-ID": attacker["id"]},
    )
    retrieval_response = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": attacker["id"]},
        json={"query": "How are migrations applied?"},
    )

    assert read_response.status_code == 404
    assert retrieval_response.status_code == 404
    assert len(embedding_provider.calls) == calls_before_attack


def test_deleting_knowledge_base_cascades_documents_chunks_and_qa_logs(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
    t17_database: Engine,
) -> None:
    client, _embedding_provider, _chat_provider = t17_client
    user = _create_user(client, "t17-cascade-owner")
    knowledge_base = _create_knowledge_base(client, user, "Disposable docs")
    assert _upload_markdown(client, user, knowledge_base).status_code == 202
    answer = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "How are migrations applied?",
        },
    )
    assert answer.status_code == 200

    deleted = client.delete(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}",
        headers={"X-User-ID": user["id"]},
    )

    assert deleted.status_code == 204
    with Session(t17_database) as session:
        for model in (KnowledgeBase, Document, Chunk, QALog):
            assert session.scalar(select(func.count()).select_from(model)) == 0


def test_duplicate_file_does_not_create_a_second_index(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
    t17_database: Engine,
) -> None:
    client, _embedding_provider, _chat_provider = t17_client
    user = _create_user(client, "t17-duplicate-owner")
    knowledge_base = _create_knowledge_base(client, user, "Deduplicated docs")

    first = _upload_markdown(client, user, knowledge_base)
    with Session(t17_database) as session:
        first_counts = (
            session.scalar(select(func.count()).select_from(Document)),
            session.scalar(select(func.count()).select_from(Chunk)),
        )
    duplicate = _upload_markdown(
        client,
        user,
        knowledge_base,
        filename="renamed-copy.markdown",
    )

    assert first.status_code == 202
    assert duplicate.status_code == 409
    with Session(t17_database) as session:
        assert (
            session.scalar(select(func.count()).select_from(Document)),
            session.scalar(select(func.count()).select_from(Chunk)),
        ) == first_counts


def test_upload_rejects_unsupported_and_oversized_files(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _embedding_provider, _chat_provider = t17_client
    user = _create_user(client, "t17-upload-validation")
    knowledge_base = _create_knowledge_base(client, user, "Validated docs")

    unsupported = _upload_markdown(
        client,
        user,
        knowledge_base,
        filename="notes.txt",
    )
    monkeypatch.setattr(documents_api, "MAX_UPLOAD_SIZE_BYTES", 4)
    oversized = _upload_markdown(
        client,
        user,
        knowledge_base,
        content=b"12345",
    )

    assert unsupported.status_code == 415
    assert oversized.status_code == 413


def test_github_import_rejects_invalid_repository_url_before_loading(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _embedding_provider, _chat_provider = t17_client
    user = _create_user(client, "t17-github-validation")
    knowledge_base = _create_knowledge_base(client, user, "GitHub docs")
    monkeypatch.setattr(
        documents_api.LoaderFactory,
        "create",
        classmethod(
            lambda _cls, _source_type: pytest.fail(
                "loader must not run for an invalid GitHub URL"
            )
        ),
    )

    response = client.post(
        "/api/v1/documents/github",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "repository_url": "https://example.com/acme/widgets",
        },
    )

    assert response.status_code == 400
    assert "github.com" in response.json()["detail"].lower()


def test_qa_filters_fabricated_llm_citations(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
) -> None:
    client, _embedding_provider, chat_provider = t17_client
    chat_provider.fabricate_citation = True
    user = _create_user(client, "t17-citation-filter")
    knowledge_base = _create_knowledge_base(client, user, "Grounded docs")
    assert _upload_markdown(client, user, knowledge_base).status_code == 202

    response = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "How are migrations applied?",
        },
    )

    assert response.status_code == 200
    assert response.json()["insufficient_context"] is False
    assert len(response.json()["citations"]) == 1
    assert response.json()["citations"][0]["quote"] == "alembic upgrade head"
    assert "fabricated" not in json.dumps(response.json()["citations"])


def test_empty_knowledge_base_refuses_without_calling_chat_model(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
) -> None:
    client, _embedding_provider, chat_provider = t17_client
    user = _create_user(client, "t17-empty-kb")
    knowledge_base = _create_knowledge_base(client, user, "Empty docs")

    response = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "What is the migration command?",
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == REFUSAL_ANSWER
    assert response.json()["insufficient_context"] is True
    assert response.json()["retrieval_results"] == []
    assert response.json()["citations"] == []
    assert chat_provider.calls == []


def test_rerank_switch_controls_second_stage_scoring(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _embedding_provider, _chat_provider = t17_client
    reranker = RecordingReranker()
    monkeypatch.setattr(app.state, "reranker", reranker, raising=False)
    user = _create_user(client, "t17-rerank-switch")
    knowledge_base = _create_knowledge_base(client, user, "Rerank docs")
    assert _upload_markdown(client, user, knowledge_base).status_code == 202
    path = f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve"

    disabled = client.post(
        path,
        headers={"X-User-ID": user["id"]},
        json={"query": "migration", "rerank": False},
    )
    enabled = client.post(
        path,
        headers={"X-User-ID": user["id"]},
        json={"query": "migration", "rerank": True},
    )

    assert disabled.status_code == 200
    assert enabled.status_code == 200
    assert "rerank_score" not in disabled.json()[0]
    assert enabled.json()[0]["rerank_score"] == pytest.approx(0.75)
    assert len(reranker.calls) == 1


def test_embedding_dimension_mismatch_fails_before_search() -> None:
    class WrongDimensionProvider(DeterministicEmbeddingProvider):
        def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _text in texts]

    class EmptyRepository:
        embedding_dimension = 3

        def search_similar(self, **_values: object) -> list[VectorSearchResult]:
            pytest.fail("search must not run with an invalid query embedding")

    service = VectorRetrievalService(
        WrongDimensionProvider(),
        cast(ChunkRepository, EmptyRepository()),
    )

    with pytest.raises(
        EmbeddingDimensionError,
        match="dimension 2; expected 3",
    ):
        service.retrieve(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query="migration",
        )


def test_evaluation_retrieval_formulas_use_rank_and_expected_sources() -> None:
    expected_knowledge_base = uuid4()
    cases = [
        EvaluationCase.model_validate(
            {
                "id": "rank-two-hit",
                "knowledge_base_id": str(expected_knowledge_base),
                "question": "Where is the guide?",
                "expected_sources": [{"document_name": "guide.md"}],
                "reference_answer": "In the guide.",
                "tags": ["single_document_fact"],
            }
        ),
        EvaluationCase.model_validate(
            {
                "id": "miss",
                "knowledge_base_id": str(expected_knowledge_base),
                "question": "Where is the missing page?",
                "expected_sources": [{"document_name": "missing.md"}],
                "reference_answer": "Not retrieved.",
                "tags": ["single_document_fact"],
            }
        ),
    ]

    def result(document_names: Sequence[str]) -> QAQueryResult:
        retrieved = [
            VectorSearchResult(
                chunk_id=uuid4(),
                document_id=uuid4(),
                content="content",
                page_number=None,
                heading=None,
                vector_score=1.0 - index / 10,
                document_name=name,
            )
            for index, name in enumerate(document_names)
        ]
        return QAQueryResult(
            answer="answer",
            citations=[],
            insufficient_context=False,
            retrieval_results=retrieved,
            metrics=QAMetrics(0, 0, 0, 0, 10, None, None, None),
            citation_validity=1.0,
            citation_coverage=1.0,
        )

    metrics = calculate_metrics(
        [
            (cases[0], result(["other.md", "guide.md"])),
            (cases[1], result(["other.md"])),
        ],
        top_k=2,
    )

    assert metrics["hit_rate@2"] == pytest.approx(0.5)
    assert metrics["recall@2"] == pytest.approx(0.5)
    assert metrics["mrr"] == pytest.approx(0.25)
    assert metrics["case_results"][0]["first_relevant_rank"] == 2


def test_minimal_end_to_end_markdown_rag_flow_validates_citation(
    t17_client: tuple[
        TestClient,
        DeterministicEmbeddingProvider,
        RecordingChatProvider,
    ],
) -> None:
    client, _embedding_provider, chat_provider = t17_client

    user = _create_user(client, "t17-e2e-user")
    knowledge_base = _create_knowledge_base(client, user, "Operations")
    imported = _upload_markdown(client, user, knowledge_base)
    assert imported.status_code == 202
    document_id = imported.json()["id"]
    detail = client.get(
        f"/api/v1/documents/{document_id}",
        headers={"X-User-ID": user["id"]},
    )
    assert detail.status_code == 200
    assert detail.json()["status"] == "ready"
    assert detail.json()["chunk_count"] == 1

    retrieved = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": user["id"]},
        json={"query": "How do I apply database migrations?"},
    )
    assert retrieved.status_code == 200
    assert len(retrieved.json()) == 1

    answered = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "How do I apply database migrations?",
        },
    )
    assert answered.status_code == 200
    body = answered.json()
    assert body["answer"] == "Run alembic upgrade head."
    assert body["insufficient_context"] is False
    assert len(body["citations"]) == 1
    citation = body["citations"][0]
    retrieved_by_id = {
        item["chunk_id"]: item for item in body["retrieval_results"]
    }
    assert citation["chunk_id"] in retrieved_by_id
    assert citation["quote"] in retrieved_by_id[citation["chunk_id"]]["content"]
    assert citation["document_name"] == "guide.md"
    assert citation["heading"] == "Migrations"
    assert len(chat_provider.calls) == 1
