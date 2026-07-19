"""API tests for the T08 document import pipeline."""

from collections.abc import Generator, Sequence
from types import SimpleNamespace
from uuid import UUID

from fastapi.testclient import TestClient
import pymupdf
import pytest
from sqlalchemy import Engine, create_engine, event, func, select
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import documents as documents_api
from app.database import Base, get_db
from app.main import app
from app.models import Chunk, Document, KnowledgeBase, User
from app.services.loaders import ParsedDocument, ParsedSection


TABLES = [User.__table__, KnowledgeBase.__table__, Document.__table__, Chunk.__table__]


class WordTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[str]:
        return text.split()


class FakeEmbeddingProvider:
    dimension = 3
    tokenizer = WordTokenizer()

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        return [
            [float(index), float(len(text)), 1.0]
            for index, text in enumerate(texts)
        ]


class FailingEmbeddingProvider(FakeEmbeddingProvider):
    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        raise RuntimeError("embedding service unavailable")


@pytest.fixture()
def document_database() -> Generator[Engine, None, None]:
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
def document_client(document_database: Engine) -> Generator[TestClient, None, None]:
    def override_get_db() -> Generator[Session, None, None]:
        with Session(document_database) as session:
            yield session

    provider = FakeEmbeddingProvider()
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[
        documents_api.get_document_embedding_provider
    ] = lambda: provider
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(
            documents_api.get_document_embedding_provider,
            None,
        )


def create_user_and_knowledge_base(
    client: TestClient,
    *,
    username: str,
    knowledge_base_name: str,
) -> tuple[dict[str, str], dict[str, str]]:
    user_response = client.post("/api/v1/users", json={"username": username})
    assert user_response.status_code == 201
    user = user_response.json()
    headers = {"X-User-ID": user["id"]}
    knowledge_base_response = client.post(
        "/api/v1/knowledge-bases",
        headers=headers,
        json={"name": knowledge_base_name},
    )
    assert knowledge_base_response.status_code == 201
    return user, knowledge_base_response.json()


def upload_markdown(
    client: TestClient,
    *,
    user_id: str,
    knowledge_base_id: str,
    content: bytes = b"# Intro\n\nIndex this documentation.",
    filename: str = "guide.md",
    chunk_size: int = 256,
) -> object:
    return client.post(
        "/api/v1/documents/upload",
        headers={"X-User-ID": user_id},
        data={
            "knowledge_base_id": knowledge_base_id,
            "chunk_size": str(chunk_size),
        },
        files={"file": (filename, content, "text/markdown")},
    )


def make_pdf(text: str) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_upload_indexes_lists_and_deletes_document_chunks(
    document_client: TestClient,
    document_database: Engine,
) -> None:
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="document-owner",
        knowledge_base_name="Technical docs",
    )

    response = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=knowledge_base["id"],
    )

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    assert response.json()["chunk_size"] == 256
    document_id = response.json()["id"]

    detail = document_client.get(
        f"/api/v1/documents/{document_id}",
        headers={"X-User-ID": user["id"]},
    )
    assert detail.status_code == 200
    assert detail.json()["status"] == "ready"
    assert detail.json()["error_message"] is None
    assert detail.json()["chunk_count"] == 1

    listing = document_client.get(
        "/api/v1/documents",
        headers={"X-User-ID": user["id"]},
        params={"knowledge_base_id": knowledge_base["id"]},
    )
    assert [item["id"] for item in listing.json()] == [document_id]
    assert listing.json()[0]["chunk_count"] == 1

    with Session(document_database) as db:
        chunks = list(db.scalars(select(Chunk).order_by(Chunk.chunk_index)))
        assert len(chunks) == 1
        assert chunks[0].document_id == UUID(document_id)
        assert chunks[0].heading == "Intro"

    deleted = document_client.delete(
        f"/api/v1/documents/{document_id}",
        headers={"X-User-ID": user["id"]},
    )
    assert deleted.status_code == 204
    with Session(document_database) as db:
        assert db.scalar(select(func.count()).select_from(Document)) == 0
        assert db.scalar(select(func.count()).select_from(Chunk)) == 0


def test_duplicate_hash_is_scoped_to_one_knowledge_base(
    document_client: TestClient,
) -> None:
    user, first_knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="duplicate-owner",
        knowledge_base_name="First",
    )
    headers = {"X-User-ID": user["id"]}
    second_response = document_client.post(
        "/api/v1/knowledge-bases",
        headers=headers,
        json={"name": "Second"},
    )
    second_knowledge_base = second_response.json()

    first = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=first_knowledge_base["id"],
    )
    duplicate = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=first_knowledge_base["id"],
        filename="copy.markdown",
    )
    other_chunk_size = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=first_knowledge_base["id"],
        filename="guide-512.md",
        chunk_size=512,
    )
    other_knowledge_base = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=second_knowledge_base["id"],
    )

    assert first.status_code == 202
    assert duplicate.status_code == 409
    assert other_chunk_size.status_code == 202
    assert other_knowledge_base.status_code == 202


def test_pdf_upload_preserves_page_location(
    document_client: TestClient,
    document_database: Engine,
) -> None:
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="pdf-owner",
        knowledge_base_name="PDF docs",
    )

    response = document_client.post(
        "/api/v1/documents/upload",
        headers={"X-User-ID": user["id"]},
        data={"knowledge_base_id": knowledge_base["id"], "chunk_size": "512"},
        files={
            "file": (
                "manual.PDF",
                make_pdf("PDF documentation"),
                "application/pdf",
            )
        },
    )

    assert response.status_code == 202
    with Session(document_database) as db:
        chunk = db.scalar(
            select(Chunk).where(Chunk.document_id == UUID(response.json()["id"]))
        )
        assert chunk is not None
        assert chunk.page_number == 1


def test_processing_failure_is_persisted_and_leaves_no_chunks(
    document_client: TestClient,
    document_database: Engine,
) -> None:
    app.dependency_overrides[
        documents_api.get_document_embedding_provider
    ] = lambda: FailingEmbeddingProvider()
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="failure-owner",
        knowledge_base_name="Failure docs",
    )

    response = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=knowledge_base["id"],
    )
    document_id = response.json()["id"]
    detail = document_client.get(
        f"/api/v1/documents/{document_id}",
        headers={"X-User-ID": user["id"]},
    )

    assert detail.json()["status"] == "failed"
    assert detail.json()["error_message"] == "embedding service unavailable"
    with Session(document_database) as db:
        assert db.scalar(select(func.count()).select_from(Chunk)) == 0


def test_file_validation_rejects_extension_and_size(
    document_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="validation-owner",
        knowledge_base_name="Validation docs",
    )

    unsupported = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=knowledge_base["id"],
        filename="notes.txt",
    )
    monkeypatch.setattr(documents_api, "MAX_UPLOAD_SIZE_BYTES", 4)
    oversized = upload_markdown(
        document_client,
        user_id=user["id"],
        knowledge_base_id=knowledge_base["id"],
        content=b"12345",
    )
    invalid_chunk_size = document_client.post(
        "/api/v1/documents/upload",
        headers={"X-User-ID": user["id"]},
        data={"knowledge_base_id": knowledge_base["id"], "chunk_size": "128"},
        files={"file": ("guide.md", b"content", "text/markdown")},
    )

    assert unsupported.status_code == 415
    assert oversized.status_code == 413
    assert invalid_chunk_size.status_code == 422


def test_github_readme_import_uses_shared_pipeline(
    document_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="github-owner",
        knowledge_base_name="Repository docs",
    )
    parsed = ParsedDocument(
        text="# Project\n\nPublic README.",
        source_type="github_readme",
        source_name="README.md",
        sections=[
            ParsedSection(
                text="Public README.",
                heading="Project",
                metadata={
                    "repository_url": "https://github.com/acme/widgets",
                    "default_branch": "main",
                    "readme_path": "README.md",
                },
            )
        ],
    )
    loader = SimpleNamespace(load=lambda _repository_url: parsed)
    monkeypatch.setattr(
        documents_api.LoaderFactory,
        "create",
        classmethod(lambda _cls, _source_type: loader),
    )

    response = document_client.post(
        "/api/v1/documents/github",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "repository_url": "https://github.com/acme/widgets.git",
            "chunk_size": 512,
        },
    )

    assert response.status_code == 202
    document_id = response.json()["id"]
    detail = document_client.get(
        f"/api/v1/documents/{document_id}",
        headers={"X-User-ID": user["id"]},
    )
    assert detail.json()["source_type"] == "github_readme"
    assert detail.json()["source_url"] == "https://github.com/acme/widgets"
    assert detail.json()["status"] == "ready"


def test_github_download_failure_is_saved_on_document(
    document_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="github-failure-owner",
        knowledge_base_name="Unavailable repository",
    )
    loader = SimpleNamespace(
        load=lambda _repository_url: (_ for _ in ()).throw(
            documents_api.LoaderError("GitHub README was not found")
        )
    )
    monkeypatch.setattr(
        documents_api.LoaderFactory,
        "create",
        classmethod(lambda _cls, _source_type: loader),
    )

    response = document_client.post(
        "/api/v1/documents/github",
        headers={"X-User-ID": user["id"]},
        json={
            "knowledge_base_id": knowledge_base["id"],
            "repository_url": "https://github.com/acme/missing",
        },
    )

    assert response.status_code == 202
    assert response.json()["status"] == "failed"
    assert response.json()["error_message"] == "GitHub README was not found"


def test_document_reads_are_owner_isolated(document_client: TestClient) -> None:
    owner, knowledge_base = create_user_and_knowledge_base(
        document_client,
        username="isolated-owner",
        knowledge_base_name="Private docs",
    )
    other, _ = create_user_and_knowledge_base(
        document_client,
        username="other-user",
        knowledge_base_name="Other docs",
    )
    uploaded = upload_markdown(
        document_client,
        user_id=owner["id"],
        knowledge_base_id=knowledge_base["id"],
    )

    hidden_detail = document_client.get(
        f"/api/v1/documents/{uploaded.json()['id']}",
        headers={"X-User-ID": other["id"]},
    )
    hidden_list = document_client.get(
        "/api/v1/documents",
        headers={"X-User-ID": other["id"]},
    )
    forbidden_upload = upload_markdown(
        document_client,
        user_id=other["id"],
        knowledge_base_id=knowledge_base["id"],
        content=b"Other content",
    )

    assert hidden_detail.status_code == 404
    assert hidden_list.json() == []
    assert forbidden_upload.status_code == 404
