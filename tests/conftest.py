"""Shared pytest fixtures."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Create an isolated test client for the FastAPI application."""

    with TestClient(app) as test_client:
        yield test_client
