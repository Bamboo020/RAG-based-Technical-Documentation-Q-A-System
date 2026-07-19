"""Tests for the Streamlit-to-FastAPI HTTP boundary."""

from __future__ import annotations

import json

import httpx
import pytest

from ui.api_client import APIError, RAGAPIClient


def test_client_uses_public_api_routes_and_user_header() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path == "/api/v1/users":
            return httpx.Response(201, json={"id": "user-1", "username": "alice"})
        if path == "/api/v1/knowledge-bases" and request.method == "GET":
            return httpx.Response(200, json=[{"id": "kb-1", "name": "Docs"}])
        if path == "/api/v1/knowledge-bases":
            return httpx.Response(201, json={"id": "kb-1", "name": "Docs"})
        if path == "/api/v1/documents" and request.method == "GET":
            return httpx.Response(200, json=[])
        if path == "/api/v1/documents/upload":
            return httpx.Response(202, json={"id": "doc-1", "filename": "guide.md"})
        if path == "/api/v1/documents/github":
            return httpx.Response(202, json={"id": "doc-2", "filename": "README.md"})
        if path == "/api/v1/documents/doc-1":
            return httpx.Response(204)
        if path == "/api/v1/qa/query":
            return httpx.Response(200, json={"answer": "Use Alembic."})
        if path == "/api/v1/experiments" and request.method == "POST":
            return httpx.Response(201, json={"run_id": "matrix-1"})
        if path == "/api/v1/experiments" and request.method == "GET":
            return httpx.Response(200, json=[{"run_id": "matrix-1"}])
        if path == "/api/v1/experiments/matrix-1":
            return httpx.Response(200, json={"run_id": "matrix-1"})
        raise AssertionError(f"Unexpected request: {request.method} {path}")

    client = RAGAPIClient(
        "http://api.test/",
        transport=httpx.MockTransport(handler),
    )
    try:
        assert client.create_user("alice")["id"] == "user-1"
        assert client.list_knowledge_bases("user-1")[0]["id"] == "kb-1"
        client.create_knowledge_base(
            "user-1",
            name="Docs",
            description="Technical docs",
        )
        client.list_documents("user-1", "kb-1")
        client.upload_document(
            "user-1",
            knowledge_base_id="kb-1",
            chunk_size=512,
            filename="guide.md",
            content=b"# Guide",
            content_type="text/markdown",
        )
        client.import_github(
            "user-1",
            knowledge_base_id="kb-1",
            repository_url="https://github.com/acme/docs",
            chunk_size=1024,
        )
        client.delete_document("user-1", "doc-1")
        assert client.ask(
            "user-1",
            knowledge_base_id="kb-1",
            question="How?",
            candidate_k=10,
            final_k=3,
            use_rerank=True,
        )["answer"] == "Use Alembic."
        assert client.run_experiment(
            "user-1",
            run_all=False,
            chunk_size=256,
            top_k=3,
            use_rerank=False,
        )["run_id"] == "matrix-1"
        assert client.list_experiments("user-1")[0]["run_id"] == "matrix-1"
        assert client.get_experiment("user-1", "matrix-1")["run_id"] == "matrix-1"
    finally:
        client.close()

    authenticated = [request for request in requests if request.url.path != "/api/v1/users"]
    assert authenticated
    assert all(request.headers["X-User-ID"] == "user-1" for request in authenticated)

    document_list = next(
        request
        for request in requests
        if request.url.path == "/api/v1/documents" and request.method == "GET"
    )
    assert document_list.url.params["knowledge_base_id"] == "kb-1"

    upload = next(request for request in requests if request.url.path.endswith("/upload"))
    upload_body = upload.read()
    assert b'name="knowledge_base_id"' in upload_body
    assert b"kb-1" in upload_body
    assert b'name="chunk_size"' in upload_body
    assert b"512" in upload_body
    assert b'filename="guide.md"' in upload_body
    assert b"# Guide" in upload_body

    qa_request = next(request for request in requests if request.url.path == "/api/v1/qa/query")
    assert json.loads(qa_request.content) == {
        "knowledge_base_id": "kb-1",
        "question": "How?",
        "candidate_k": 10,
        "final_k": 3,
        "use_rerank": True,
    }

    experiment_request = next(
        request
        for request in requests
        if request.url.path == "/api/v1/experiments" and request.method == "POST"
    )
    assert json.loads(experiment_request.content) == {
        "run_all": False,
        "chunk_size": 256,
        "top_k": 3,
        "use_rerank": False,
    }


def test_client_exposes_fastapi_validation_message() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            422,
            json={"detail": [{"msg": "final_k must not exceed candidate_k"}]},
        )

    client = RAGAPIClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(APIError, match="final_k must not exceed candidate_k") as exc_info:
            client.ask(
                "user-1",
                knowledge_base_id="kb-1",
                question="How?",
                candidate_k=2,
                final_k=3,
                use_rerank=False,
            )
    finally:
        client.close()

    assert exc_info.value.status_code == 422


def test_client_turns_connection_failure_into_readable_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = RAGAPIClient(
        "http://api.test",
        transport=httpx.MockTransport(handler),
    )
    try:
        with pytest.raises(APIError, match="无法连接 FastAPI 服务"):
            client.create_user("alice")
    finally:
        client.close()
