"""API and ownership-isolation tests for T04."""

from collections.abc import Generator
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine, event, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.main import app
from app.models import Chunk, Document, KnowledgeBase, User


T04_TABLES = [
    User.__table__,
    KnowledgeBase.__table__,
    Document.__table__,
    Chunk.__table__,
]


@pytest.fixture()
def api_database() -> Generator[Engine, None, None]:
    """Create an in-memory database with SQLite foreign keys enabled."""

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

    Base.metadata.create_all(engine, tables=T04_TABLES)
    try:
        yield engine
    finally:
        Base.metadata.drop_all(engine, tables=reversed(T04_TABLES))
        engine.dispose()


@pytest.fixture()
def api_client(api_database: Engine) -> Generator[TestClient, None, None]:
    """Use the temporary database for T04 API requests."""

    def override_get_db() -> Generator[Session, None, None]:
        with Session(api_database) as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


def create_user(client: TestClient, username: str) -> dict[str, str]:
    response = client.post("/api/v1/users", json={"username": username})
    assert response.status_code == 201
    return response.json()


def user_headers(user: dict[str, str]) -> dict[str, str]:
    return {"X-User-ID": user["id"]}


def test_users_can_be_created_and_read(api_client: TestClient) -> None:
    user = create_user(api_client, "alice")

    response = api_client.get(f"/api/v1/users/{user['id']}")

    assert response.status_code == 200
    assert response.json() == user


def test_unknown_or_missing_user_header_is_rejected(api_client: TestClient) -> None:
    missing = api_client.get("/api/v1/knowledge-bases")
    unknown = api_client.get(
        "/api/v1/knowledge-bases",
        headers={"X-User-ID": "9e76ce2e-0f56-4c60-9cdf-b0c82fb6849e"},
    )

    assert missing.status_code == 401
    assert unknown.status_code == 401


def test_knowledge_base_reads_and_deletes_are_isolated(
    api_client: TestClient,
) -> None:
    alice = create_user(api_client, "alice")
    bob = create_user(api_client, "bob")
    alice_headers = user_headers(alice)
    bob_headers = user_headers(bob)

    alice_kb_response = api_client.post(
        "/api/v1/knowledge-bases",
        headers=alice_headers,
        json={"name": "Alice docs", "description": "Private"},
    )
    bob_kb_response = api_client.post(
        "/api/v1/knowledge-bases",
        headers=bob_headers,
        json={"name": "Bob docs"},
    )
    assert alice_kb_response.status_code == 201
    assert bob_kb_response.status_code == 201
    alice_kb = alice_kb_response.json()
    bob_kb = bob_kb_response.json()

    alice_list = api_client.get("/api/v1/knowledge-bases", headers=alice_headers)
    bob_list = api_client.get("/api/v1/knowledge-bases", headers=bob_headers)
    assert [item["id"] for item in alice_list.json()] == [alice_kb["id"]]
    assert [item["id"] for item in bob_list.json()] == [bob_kb["id"]]

    assert (
        api_client.get(
            f"/api/v1/knowledge-bases/{alice_kb['id']}", headers=bob_headers
        ).status_code
        == 404
    )
    assert (
        api_client.delete(
            f"/api/v1/knowledge-bases/{alice_kb['id']}", headers=bob_headers
        ).status_code
        == 404
    )
    assert (
        api_client.get(
            f"/api/v1/knowledge-bases/{alice_kb['id']}", headers=alice_headers
        ).status_code
        == 200
    )


def test_deleting_knowledge_base_cascades_to_documents_and_chunks(
    api_client: TestClient,
    api_database: Engine,
) -> None:
    user = create_user(api_client, "cascade-owner")
    headers = user_headers(user)
    knowledge_base_response = api_client.post(
        "/api/v1/knowledge-bases",
        headers=headers,
        json={"name": "Disposable"},
    )
    knowledge_base_id = knowledge_base_response.json()["id"]

    with Session(api_database) as session:
        document = Document(
            user_id=UUID(user["id"]),
            knowledge_base_id=UUID(knowledge_base_id),
            filename="example.md",
            source_type="markdown",
            content_hash="a" * 64,
        )
        session.add(document)
        session.flush()
        session.add(
            Chunk(
                user_id=UUID(user["id"]),
                knowledge_base_id=UUID(knowledge_base_id),
                document_id=document.id,
                content="Example content",
                chunk_index=0,
                chunk_size=256,
                overlap=0,
                embedding=[0.1, 0.2],
            )
        )
        session.commit()

    response = api_client.delete(
        f"/api/v1/knowledge-bases/{knowledge_base_id}", headers=headers
    )

    assert response.status_code == 204
    with Session(api_database) as session:
        assert session.scalar(select(func.count()).select_from(KnowledgeBase)) == 0
        assert session.scalar(select(func.count()).select_from(Document)) == 0
        assert session.scalar(select(func.count()).select_from(Chunk)) == 0
