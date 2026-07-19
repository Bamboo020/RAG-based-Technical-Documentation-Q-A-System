"""Tests for the backend health endpoint."""

from fastapi.testclient import TestClient
from types import SimpleNamespace

from app import main


def test_api_root_redirects_to_documentation(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/docs"


def test_health(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_readiness_reports_database_and_embedding_checks(
    client: TestClient,
    monkeypatch,
) -> None:
    provider = object()
    client.app.state.embedding_provider = provider
    monkeypatch.setattr(
        main,
        "settings",
        SimpleNamespace(embedding_model="configured"),
    )
    monkeypatch.setattr(main, "get_engine", lambda: object())
    monkeypatch.setattr(
        main,
        "database_readiness_checks",
        lambda _engine: {"database": "ok", "migration": "head"},
    )

    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {
            "database": "ok",
            "migration": "head",
            "embedding": "ok",
        },
    }


def test_readiness_returns_503_when_database_is_unavailable(
    client: TestClient,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        main,
        "settings",
        SimpleNamespace(embedding_model=""),
    )
    monkeypatch.setattr(main, "get_engine", lambda: object())
    monkeypatch.setattr(
        main,
        "database_readiness_checks",
        lambda _engine: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    response = client.get("/ready")

    assert response.status_code == 503
