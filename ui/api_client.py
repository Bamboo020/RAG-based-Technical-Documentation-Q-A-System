"""HTTP client used by the Streamlit demo.

This module is deliberately independent from the backend's repositories and
database session so the UI can only interact with application data through the
public FastAPI surface.
"""

from __future__ import annotations

from typing import Any

import httpx


class APIError(RuntimeError):
    """A user-readable FastAPI or network error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class RAGAPIClient:
    """Small typed-by-convention wrapper around the demo's FastAPI routes."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
        )

    def close(self) -> None:
        """Close the underlying connection pool."""

        self._client.close()

    def create_user(self, username: str) -> dict[str, Any]:
        return self._request("POST", "/api/v1/users", json={"username": username})

    def get_user(self, user_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/users/{user_id}")

    def list_knowledge_bases(self, user_id: str) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/v1/knowledge-bases",
            headers=self._user_headers(user_id),
        )

    def create_knowledge_base(
        self,
        user_id: str,
        *,
        name: str,
        description: str | None,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/knowledge-bases",
            headers=self._user_headers(user_id),
            json={"name": name, "description": description or None},
        )

    def list_documents(
        self,
        user_id: str,
        knowledge_base_id: str,
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            "/api/v1/documents",
            headers=self._user_headers(user_id),
            params={"knowledge_base_id": knowledge_base_id},
        )

    def upload_document(
        self,
        user_id: str,
        *,
        knowledge_base_id: str,
        chunk_size: int,
        filename: str,
        content: bytes,
        content_type: str,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/documents/upload",
            headers=self._user_headers(user_id),
            data={
                "knowledge_base_id": knowledge_base_id,
                "chunk_size": str(chunk_size),
            },
            files={"file": (filename, content, content_type)},
        )

    def import_github(
        self,
        user_id: str,
        *,
        knowledge_base_id: str,
        repository_url: str,
        chunk_size: int,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/documents/github",
            headers=self._user_headers(user_id),
            json={
                "knowledge_base_id": knowledge_base_id,
                "repository_url": repository_url,
                "chunk_size": chunk_size,
            },
        )

    def delete_document(self, user_id: str, document_id: str) -> None:
        self._request(
            "DELETE",
            f"/api/v1/documents/{document_id}",
            headers=self._user_headers(user_id),
        )

    def ask(
        self,
        user_id: str,
        *,
        knowledge_base_id: str,
        question: str,
        candidate_k: int,
        final_k: int,
        use_rerank: bool,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/qa/query",
            headers=self._user_headers(user_id),
            json={
                "knowledge_base_id": knowledge_base_id,
                "question": question,
                "candidate_k": candidate_k,
                "final_k": final_k,
                "use_rerank": use_rerank,
            },
        )

    def run_experiment(
        self,
        user_id: str,
        *,
        run_all: bool,
        chunk_size: int,
        top_k: int,
        use_rerank: bool,
    ) -> dict[str, Any]:
        """Run one selected configuration or the complete 18-point matrix."""

        return self._request(
            "POST",
            "/api/v1/experiments",
            headers=self._user_headers(user_id),
            json={
                "run_all": run_all,
                "chunk_size": chunk_size,
                "top_k": top_k,
                "use_rerank": use_rerank,
            },
            timeout=3600.0,
        )

    def list_experiments(self, user_id: str) -> list[dict[str, Any]]:
        """List saved experiment progress and results for one user."""

        return self._request(
            "GET",
            "/api/v1/experiments",
            headers=self._user_headers(user_id),
        )

    def get_experiment(self, user_id: str, run_id: str) -> dict[str, Any]:
        """Reload one saved experiment snapshot."""

        return self._request(
            "GET",
            f"/api/v1/experiments/{run_id}",
            headers=self._user_headers(user_id),
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.RequestError as exc:
            raise APIError(
                f"无法连接 FastAPI 服务（{self.base_url}）：{exc}"
            ) from exc

        if response.is_error:
            raise APIError(
                _response_error_message(response),
                status_code=response.status_code,
            )
        if response.status_code == 204 or not response.content:
            return None
        return response.json()

    @staticmethod
    def _user_headers(user_id: str) -> dict[str, str]:
        return {"X-User-ID": user_id}


def _response_error_message(response: httpx.Response) -> str:
    """Extract FastAPI's detail field without exposing an unreadable payload."""

    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None

    if isinstance(detail, str):
        return detail
    if isinstance(detail, list):
        messages = [
            str(item.get("msg"))
            for item in detail
            if isinstance(item, dict) and item.get("msg")
        ]
        if messages:
            return "; ".join(messages)
    return f"FastAPI 请求失败（HTTP {response.status_code}）"


__all__ = ["APIError", "RAGAPIClient"]
