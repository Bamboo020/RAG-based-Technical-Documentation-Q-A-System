"""Tests for T12 complete question-answer API and orchestration."""

from __future__ import annotations

from collections.abc import Generator, Mapping, Sequence
import json
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import Engine, create_engine, event, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import qa as qa_api
from app.database import get_db
from app.main import app
from app.models import KnowledgeBase, QALog, User
from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.repositories.qa_logs import QALogRepository
from app.services.generation import StructuredChatResult, TokenUsage
from app.services.qa import QAQueryService


@compiles(JSONB, "sqlite")
def compile_jsonb_for_sqlite(_type: JSONB, _compiler: object, **_kwargs: object) -> str:
    """Use SQLite JSON storage only for isolated API tests."""

    return "JSON"


TABLES = [User.__table__, KnowledgeBase.__table__, QALog.__table__]


class FakeEmbeddingProvider:
    dimension = 3
    tokenizer = object()

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, 0.0, 0.0] for _text in texts]


class FakeChatProvider:
    def __init__(
        self,
        payload: Mapping[str, Any],
        *,
        input_tokens: int = 120,
        output_tokens: int = 30,
    ) -> None:
        self.payload = payload
        self.usage = TokenUsage(input_tokens, output_tokens)
        self.calls: list[list[dict[str, str]]] = []

    def generate_structured(
        self, messages: Sequence[Mapping[str, str]]
    ) -> Mapping[str, Any]:
        raise AssertionError("usage-aware generation path should be used")

    def generate_structured_with_usage(
        self, messages: Sequence[Mapping[str, str]]
    ) -> StructuredChatResult:
        self.calls.append([dict(message) for message in messages])
        return StructuredChatResult(payload=self.payload, usage=self.usage)


class FakeChunkRepository:
    embedding_dimension = 3

    def __init__(self, results: Sequence[VectorSearchResult]) -> None:
        self.results = list(results)
        self.calls: list[dict[str, object]] = []

    def search_similar(self, **values: object) -> list[VectorSearchResult]:
        self.calls.append(values)
        return self.results


class FakeReranker:
    def __init__(self, scores: Sequence[float]) -> None:
        self.scores = list(scores)
        self.calls: list[tuple[str, list[str]]] = []

    def score_batch(self, query: str, chunks: Sequence[str]) -> list[float]:
        self.calls.append((query, list(chunks)))
        return self.scores


class CapturingQALogRepository:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def create(self, **values: object) -> object:
        self.calls.append(values)
        return object()


@pytest.fixture()
def qa_database() -> Generator[Engine, None, None]:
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

    for table in TABLES:
        table.create(engine)
    try:
        yield engine
    finally:
        for table in reversed(TABLES):
            table.drop(engine)
        engine.dispose()


def _answer_payload(result: VectorSearchResult) -> dict[str, object]:
    return {
        "answer": "Run alembic upgrade head.",
        "claims": [
            {
                "text": "Alembic applies migrations.",
                "citation_chunk_ids": [str(result.chunk_id)],
            }
        ],
        "citations": [
            {
                "chunk_id": str(result.chunk_id),
                "quote": "alembic upgrade head",
            }
        ],
        "insufficient_context": False,
    }


def test_service_calculates_cost_and_persists_auditable_snapshot() -> None:
    retrieved = VectorSearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="Apply migrations with alembic upgrade head.",
        page_number=3,
        heading="Migrations",
        vector_score=0.94,
        document_name="operations.md",
    )
    embedding_provider = FakeEmbeddingProvider()
    chunk_repository = FakeChunkRepository([retrieved])
    chat_provider = FakeChatProvider(
        _answer_payload(retrieved),
        input_tokens=1_000,
        output_tokens=500,
    )
    qa_log_repository = CapturingQALogRepository()
    user_id = uuid4()
    knowledge_base_id = uuid4()
    service = QAQueryService(
        embedding_provider=embedding_provider,
        chunk_repository=cast(ChunkRepository, chunk_repository),
        chat_provider=chat_provider,
        qa_log_repository=cast(QALogRepository, qa_log_repository),
        input_cost_per_1m=2.0,
        output_cost_per_1m=6.0,
    )

    result = service.query(
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        question="  How do I migrate?  ",
    )

    assert result.answer == "Run alembic upgrade head."
    assert result.insufficient_context is False
    assert result.retrieval_results == [retrieved]
    assert result.metrics.input_tokens == 1_000
    assert result.metrics.output_tokens == 500
    assert result.metrics.estimated_cost == pytest.approx(0.005)
    assert result.metrics.embedding_ms >= 0
    assert result.metrics.retrieval_ms >= 0
    assert result.metrics.rerank_ms == 0
    assert result.metrics.generation_ms >= 0
    assert result.metrics.total_ms >= 0
    assert embedding_provider.calls == [["How do I migrate?"]]
    assert len(chat_provider.calls) == 1

    persisted = qa_log_repository.calls[0]
    assert persisted["user_id"] == user_id
    assert persisted["knowledge_base_id"] == knowledge_base_id
    assert persisted["question"] == "How do I migrate?"
    assert persisted["answer"] == result.answer
    assert persisted["citations"] == [
        {
            "chunk_id": str(retrieved.chunk_id),
            "quote": "alembic upgrade head",
            "document_name": "operations.md",
            "page_number": 3,
            "heading": "Migrations",
        }
    ]
    assert persisted["metrics"] == result.metrics.as_dict()


def test_service_reranks_before_generation_and_records_latency() -> None:
    candidates = [
        VectorSearchResult(
            uuid4(), uuid4(), "vector first", None, None, 0.95
        ),
        VectorSearchResult(
            uuid4(), uuid4(), "rerank first", 2, "Reranking", 0.80
        ),
    ]
    reranker = FakeReranker([0.1, 0.9])
    chat_provider = FakeChatProvider(_answer_payload(candidates[1]))
    service = QAQueryService(
        embedding_provider=FakeEmbeddingProvider(),
        chunk_repository=cast(
            ChunkRepository,
            FakeChunkRepository(candidates),
        ),
        chat_provider=chat_provider,
        qa_log_repository=cast(QALogRepository, CapturingQALogRepository()),
        reranker=reranker,
    )

    result = service.query(
        user_id=uuid4(),
        knowledge_base_id=uuid4(),
        question="best evidence",
        final_k=1,
        use_rerank=True,
    )

    assert result.retrieval_results[0].content == "rerank first"
    assert result.retrieval_results[0].rerank_score == 0.9
    assert result.metrics.rerank_ms >= 0
    assert reranker.calls == [
        ("best evidence", ["vector first", "rerank first"])
    ]
    prompt = json.loads(chat_provider.calls[0][1]["content"])
    assert prompt["retrieved_chunks"] == [
        {
            "chunk_id": str(candidates[1].chunk_id),
            "content": "rerank first",
        }
    ]


def test_service_refuses_empty_retrieval_without_chat_call_and_still_logs() -> None:
    chat_provider = FakeChatProvider({})
    qa_log_repository = CapturingQALogRepository()
    service = QAQueryService(
        embedding_provider=FakeEmbeddingProvider(),
        chunk_repository=cast(ChunkRepository, FakeChunkRepository([])),
        chat_provider=chat_provider,
        qa_log_repository=cast(QALogRepository, qa_log_repository),
    )

    result = service.query(
        user_id=uuid4(),
        knowledge_base_id=uuid4(),
        question="unknown topic",
    )

    assert result.insufficient_context is True
    assert result.retrieval_results == []
    assert result.citations == []
    assert result.metrics.input_tokens is None
    assert result.metrics.output_tokens is None
    assert result.metrics.estimated_cost is None
    assert chat_provider.calls == []
    assert qa_log_repository.calls[0]["answer"] == result.answer


@pytest.fixture()
def qa_client(
    qa_database: Engine,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[
    tuple[TestClient, FakeEmbeddingProvider, FakeChatProvider, VectorSearchResult],
    None,
    None,
]:
    def override_get_db() -> Generator[Session, None, None]:
        with Session(qa_database) as session:
            yield session

    retrieved = VectorSearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="Apply migrations with alembic upgrade head.",
        page_number=3,
        heading="Migrations",
        vector_score=0.94,
        document_name="operations.md",
    )
    embedding_provider = FakeEmbeddingProvider()
    chat_provider = FakeChatProvider(_answer_payload(retrieved))
    monkeypatch.setattr(
        ChunkRepository,
        "search_similar",
        lambda _repository, **_values: [retrieved],
    )
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[
        qa_api.get_qa_embedding_provider
    ] = lambda: embedding_provider
    app.dependency_overrides[qa_api.get_qa_chat_provider] = lambda: chat_provider
    try:
        with TestClient(app) as client:
            yield client, embedding_provider, chat_provider, retrieved
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(qa_api.get_qa_embedding_provider, None)
        app.dependency_overrides.pop(qa_api.get_qa_chat_provider, None)


def _create_user_and_knowledge_base(
    client: TestClient,
    username: str,
) -> tuple[dict[str, str], dict[str, str]]:
    user_response = client.post("/api/v1/users", json={"username": username})
    assert user_response.status_code == 201
    user = user_response.json()
    knowledge_base_response = client.post(
        "/api/v1/knowledge-bases",
        headers={"X-User-ID": user["id"]},
        json={"name": f"{username} docs"},
    )
    assert knowledge_base_response.status_code == 201
    return user, knowledge_base_response.json()


def test_qa_api_returns_full_response_and_writes_qa_log(
    qa_client: tuple[
        TestClient,
        FakeEmbeddingProvider,
        FakeChatProvider,
        VectorSearchResult,
    ],
    qa_database: Engine,
) -> None:
    client, embedding_provider, chat_provider, retrieved = qa_client
    user, knowledge_base = _create_user_and_knowledge_base(client, "qa-owner")

    response = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "How do I migrate?",
            "candidate_k": 12,
            "final_k": 4,
            "use_rerank": False,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Run alembic upgrade head."
    assert body["insufficient_context"] is False
    assert body["citations"][0]["chunk_id"] == str(retrieved.chunk_id)
    assert body["retrieval_results"] == [
        {
            "chunk_id": str(retrieved.chunk_id),
            "document_id": str(retrieved.document_id),
            "content": retrieved.content,
            "page_number": 3,
            "heading": "Migrations",
            "vector_score": 0.94,
            "rerank_score": None,
        }
    ]
    assert set(body["metrics"]) == {
        "embedding_ms",
        "retrieval_ms",
        "rerank_ms",
        "generation_ms",
        "total_ms",
        "input_tokens",
        "output_tokens",
        "estimated_cost",
    }
    assert body["metrics"]["input_tokens"] == 120
    assert body["metrics"]["output_tokens"] == 30
    assert body["metrics"]["estimated_cost"] == 0
    assert embedding_provider.calls == [["How do I migrate?"]]
    assert len(chat_provider.calls) == 1

    with Session(qa_database) as session:
        qa_log = session.scalar(select(QALog))
        assert qa_log is not None
        assert qa_log.user_id == UUID(user["id"])
        assert qa_log.knowledge_base_id == UUID(knowledge_base["id"])
        assert qa_log.question == "How do I migrate?"
        assert qa_log.answer == body["answer"]
        assert qa_log.citations == body["citations"]
        assert qa_log.metrics == body["metrics"]


def test_qa_api_enforces_knowledge_base_ownership_without_model_calls(
    qa_client: tuple[
        TestClient,
        FakeEmbeddingProvider,
        FakeChatProvider,
        VectorSearchResult,
    ],
) -> None:
    client, embedding_provider, chat_provider, _retrieved = qa_client
    owner, knowledge_base = _create_user_and_knowledge_base(client, "qa-private")
    other, _other_knowledge_base = _create_user_and_knowledge_base(
        client,
        "qa-other",
    )

    response = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": other["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "Show private data",
        },
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Knowledge base not found"}
    assert owner["id"] != other["id"]
    assert embedding_provider.calls == []
    assert chat_provider.calls == []


def test_qa_api_validates_final_k_before_model_calls(
    qa_client: tuple[
        TestClient,
        FakeEmbeddingProvider,
        FakeChatProvider,
        VectorSearchResult,
    ],
) -> None:
    client, embedding_provider, chat_provider, _retrieved = qa_client
    user, knowledge_base = _create_user_and_knowledge_base(client, "qa-validation")

    response = client.post(
        "/api/v1/qa/query",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "question": "question",
            "candidate_k": 3,
            "final_k": 4,
        },
    )

    assert response.status_code == 422
    assert "final_k must not exceed candidate_k" in response.text
    assert embedding_provider.calls == []
    assert chat_provider.calls == []
