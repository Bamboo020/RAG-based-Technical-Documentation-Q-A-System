"""Tests for T09 ownership-scoped pgvector retrieval."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
import pytest
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import retrieval as retrieval_api
from app.database import Base, get_db
from app.main import app
from app.models import Chunk, KnowledgeBase, User
from app.repositories.chunks import ChunkRepository, VectorSearchResult
from app.services.retrieval import VectorRetrievalService


TABLES = [User.__table__, KnowledgeBase.__table__]


class FakeEmbeddingProvider:
    dimension = 3
    tokenizer = object()

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[1.0, 0.0, 0.0] for _text in texts]


class FakeRepository:
    embedding_dimension = 3

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def search_similar(self, **values: object) -> list[VectorSearchResult]:
        self.calls.append(values)
        return []


class FakeReranker:
    def __init__(self, scores: Sequence[float]) -> None:
        self.scores = list(scores)
        self.calls: list[tuple[str, list[str]]] = []

    def score_batch(self, query: str, chunks: Sequence[str]) -> list[float]:
        self.calls.append((query, list(chunks)))
        return self.scores


class EmptyResult:
    def all(self) -> list[object]:
        return []


class CapturingSession:
    def __init__(self) -> None:
        self.statement: Any = None

    def execute(self, statement: object) -> EmptyResult:
        self.statement = statement
        return EmptyResult()


@pytest.fixture()
def retrieval_database() -> Generator[Engine, None, None]:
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

    Base.metadata.create_all(engine, tables=TABLES)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine, tables=reversed(TABLES))
        engine.dispose()


@pytest.fixture()
def retrieval_client(
    retrieval_database: Engine,
) -> Generator[tuple[TestClient, FakeEmbeddingProvider], None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        with Session(retrieval_database) as session:
            yield session

    provider = FakeEmbeddingProvider()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[
        retrieval_api.get_retrieval_embedding_provider
    ] = lambda: provider
    try:
        with TestClient(app) as client:
            yield client, provider
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(
            retrieval_api.get_retrieval_embedding_provider,
            None,
        )


def create_user_and_knowledge_base(
    client: TestClient,
    *,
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


def test_service_embeds_query_and_defaults_candidate_k_to_twenty() -> None:
    provider = FakeEmbeddingProvider()
    repository = FakeRepository()
    user_id = uuid4()
    knowledge_base_id = uuid4()

    results = VectorRetrievalService(
        provider,
        cast(ChunkRepository, repository),
    ).retrieve(
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        query="  cosine search  ",
    )

    assert results == []
    assert provider.calls == [["cosine search"]]
    assert repository.calls == [
        {
            "user_id": user_id,
            "knowledge_base_id": knowledge_base_id,
            "query_embedding": [1.0, 0.0, 0.0],
            "candidate_k": 20,
        }
    ]


def test_service_reranks_candidates_in_one_batch_and_returns_final_k() -> None:
    provider = FakeEmbeddingProvider()
    repository = FakeRepository()
    candidates = [
        VectorSearchResult(
            chunk_id=uuid4(),
            document_id=uuid4(),
            content="vector first",
            page_number=1,
            heading=None,
            vector_score=0.95,
        ),
        VectorSearchResult(
            chunk_id=uuid4(),
            document_id=uuid4(),
            content="rerank first",
            page_number=2,
            heading="Reranking",
            vector_score=0.80,
        ),
        VectorSearchResult(
            chunk_id=uuid4(),
            document_id=uuid4(),
            content="third",
            page_number=None,
            heading=None,
            vector_score=0.70,
        ),
    ]
    repository.search_similar = lambda **_values: candidates  # type: ignore[method-assign]
    reranker = FakeReranker([0.1, 0.99, 0.2])
    service = VectorRetrievalService(
        provider,
        cast(ChunkRepository, repository),
        reranker,
    )

    results = service.retrieve(
        user_id=uuid4(),
        knowledge_base_id=uuid4(),
        query="  best candidate  ",
        final_k=2,
        rerank=True,
    )

    assert [result.content for result in results] == ["rerank first", "third"]
    assert [result.rerank_score for result in results] == [0.99, 0.2]
    assert [result.vector_score for result in results] == [0.80, 0.70]
    assert reranker.calls == [
        ("best candidate", ["vector first", "rerank first", "third"])
    ]
    assert service.rerank_ms is not None
    assert service.rerank_ms >= 0


def test_service_skips_reranker_and_keeps_vector_order_when_disabled() -> None:
    provider = FakeEmbeddingProvider()
    repository = FakeRepository()
    candidates = [
        VectorSearchResult(
            uuid4(), uuid4(), f"candidate {index}", None, None, 1 - index / 10
        )
        for index in range(6)
    ]
    repository.search_similar = lambda **_values: candidates  # type: ignore[method-assign]
    reranker = FakeReranker([0.1] * 6)
    service = VectorRetrievalService(
        provider,
        cast(ChunkRepository, repository),
        reranker,
    )

    results = service.retrieve(
        user_id=uuid4(),
        knowledge_base_id=uuid4(),
        query="query",
        rerank=False,
    )

    assert results == candidates[:5]
    assert reranker.calls == []
    assert service.rerank_ms is None


@pytest.mark.parametrize("candidate_k", [0, 101])
def test_service_rejects_candidate_k_outside_allowed_range(
    candidate_k: int,
) -> None:
    provider = FakeEmbeddingProvider()
    repository = FakeRepository()

    with pytest.raises(ValueError, match="between 1 and 100"):
        VectorRetrievalService(
            provider,
            cast(ChunkRepository, repository),
        ).retrieve(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query="query",
            candidate_k=candidate_k,
        )

    assert provider.calls == []
    assert repository.calls == []


def test_service_rejects_final_k_greater_than_candidate_k() -> None:
    provider = FakeEmbeddingProvider()
    repository = FakeRepository()

    with pytest.raises(ValueError, match="final_k must not exceed candidate_k"):
        VectorRetrievalService(
            provider,
            cast(ChunkRepository, repository),
        ).retrieve(
            user_id=uuid4(),
            knowledge_base_id=uuid4(),
            query="query",
            candidate_k=5,
            final_k=6,
        )

    assert provider.calls == []
    assert repository.calls == []


def test_repository_uses_pgvector_cosine_distance_and_both_owner_filters() -> None:
    session = CapturingSession()
    user_id = uuid4()
    knowledge_base_id = uuid4()
    repository = ChunkRepository(cast(Session, session), embedding_dimension=3)

    assert repository.search_similar(
        user_id=user_id,
        knowledge_base_id=knowledge_base_id,
        query_embedding=[1.0, 0.0, 0.0],
        candidate_k=7,
    ) == []

    compiled = session.statement.compile(dialect=postgresql.dialect())
    sql = str(compiled)
    assert "chunks.embedding <=>" in sql
    assert "chunks.user_id =" in sql
    assert "chunks.knowledge_base_id =" in sql
    assert "ORDER BY (chunks.embedding <=>" in sql
    assert compiled.params["user_id_1"] == user_id
    assert compiled.params["knowledge_base_id_1"] == knowledge_base_id
    assert compiled.params["param_1"] == 7


def test_retrieval_api_isolates_other_users(
    retrieval_client: tuple[TestClient, FakeEmbeddingProvider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider = retrieval_client
    owner, owner_knowledge_base = create_user_and_knowledge_base(
        client,
        username="retrieval-owner",
    )
    other, _other_knowledge_base = create_user_and_knowledge_base(
        client,
        username="retrieval-other",
    )
    expected = VectorSearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content="Private owner content",
        page_number=4,
        heading="Isolation",
        vector_score=0.95,
    )
    repository_calls: list[dict[str, object]] = []

    def fake_search(_repository: ChunkRepository, **values: object):
        repository_calls.append(values)
        return [expected]

    monkeypatch.setattr(ChunkRepository, "search_similar", fake_search)
    path = f"/api/v1/knowledge-bases/{owner_knowledge_base['id']}/retrieve"

    owner_response = client.post(
        path,
        headers={"X-User-ID": owner["id"]},
        json={"query": "private topic"},
    )
    other_response = client.post(
        path,
        headers={"X-User-ID": other["id"]},
        json={"query": "private topic"},
    )

    assert owner_response.status_code == 200
    assert owner_response.json() == [
        {
            "chunk_id": str(expected.chunk_id),
            "document_id": str(expected.document_id),
            "content": expected.content,
            "page_number": 4,
            "heading": "Isolation",
            "vector_score": 0.95,
        }
    ]
    assert other_response.status_code == 404
    assert repository_calls == [
        {
            "user_id": UUID(owner["id"]),
            "knowledge_base_id": UUID(owner_knowledge_base["id"]),
            "query_embedding": [1.0, 0.0, 0.0],
            "candidate_k": 20,
        }
    ]
    assert provider.calls == [["private topic"]]


def test_retrieval_api_returns_rerank_score_and_latency_header(
    retrieval_client: tuple[TestClient, FakeEmbeddingProvider],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _provider = retrieval_client
    owner, knowledge_base = create_user_and_knowledge_base(
        client,
        username="rerank-owner",
    )
    candidates = [
        VectorSearchResult(uuid4(), uuid4(), "vector first", None, None, 0.95),
        VectorSearchResult(uuid4(), uuid4(), "rerank first", 7, "API", 0.8),
    ]
    reranker = FakeReranker([0.1, 0.9])
    monkeypatch.setattr(
        ChunkRepository,
        "search_similar",
        lambda _repository, **_values: candidates,
    )
    monkeypatch.setattr(app.state, "reranker", reranker, raising=False)

    response = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": owner["id"]},
        json={"query": "best", "rerank": True, "final_k": 1},
    )

    assert response.status_code == 200
    assert response.json() == [
        {
            "chunk_id": str(candidates[1].chunk_id),
            "document_id": str(candidates[1].document_id),
            "content": "rerank first",
            "page_number": 7,
            "heading": "API",
            "vector_score": 0.8,
            "rerank_score": 0.9,
        }
    ]
    assert float(response.headers["X-Rerank-Ms"]) >= 0
    assert reranker.calls == [("best", ["vector first", "rerank first"])]


@pytest.mark.parametrize("candidate_k", [0, 101])
def test_retrieval_api_validates_candidate_k(
    retrieval_client: tuple[TestClient, FakeEmbeddingProvider],
    candidate_k: int,
) -> None:
    client, provider = retrieval_client
    owner, knowledge_base = create_user_and_knowledge_base(
        client,
        username=f"candidate-{candidate_k}",
    )

    response = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": owner["id"]},
        json={"query": "query", "candidate_k": candidate_k},
    )

    assert response.status_code == 422
    assert provider.calls == []


@pytest.mark.parametrize("final_k", [0, 101])
def test_retrieval_api_validates_final_k(
    retrieval_client: tuple[TestClient, FakeEmbeddingProvider],
    final_k: int,
) -> None:
    client, provider = retrieval_client
    owner, knowledge_base = create_user_and_knowledge_base(
        client,
        username=f"final-{final_k}",
    )

    response = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": owner["id"]},
        json={"query": "query", "final_k": final_k},
    )

    assert response.status_code == 422
    assert provider.calls == []


def test_retrieval_api_rejects_final_k_greater_than_candidate_k(
    retrieval_client: tuple[TestClient, FakeEmbeddingProvider],
) -> None:
    client, provider = retrieval_client
    owner, knowledge_base = create_user_and_knowledge_base(
        client,
        username="final-greater-than-candidate",
    )

    response = client.post(
        f"/api/v1/knowledge-bases/{knowledge_base['id']}/retrieve",
        headers={"X-User-ID": owner["id"]},
        json={"query": "query", "candidate_k": 5, "final_k": 6},
    )

    assert response.status_code == 422
    assert "final_k must not exceed candidate_k" in response.text
    assert provider.calls == []
