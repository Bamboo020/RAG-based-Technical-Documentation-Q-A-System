"""Tests for centralized environment configuration."""

import pytest

from app.config import Settings


def test_default_constructor_keeps_existing_settings_interface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHAT_MODEL", "constructor-test")

    configured = Settings()

    assert configured.chat_model == "constructor-test"


def test_settings_are_loaded_from_environment() -> None:
    environment = {
        "APP_NAME": "Test RAG",
        "APP_ENVIRONMENT": "test",
        "DATABASE_URL": "postgresql+psycopg://user:pass@db:5432/test",
        "CHAT_API_KEY": "test-key",
        "CHAT_BASE_URL": "https://chat.example.test/v1",
        "CHAT_MODEL": "chat-test",
        "EMBEDDING_MODEL": "embedding-test",
        "EMBEDDING_DIMENSION": "768",
        "RERANK_MODEL": "rerank-test",
        "EVALUATION_JUDGE_ENABLED": "true",
        "EVALUATION_JUDGE_MODEL": "judge-test",
        "MODEL_INPUT_COST_PER_1M": "1.25",
        "MODEL_OUTPUT_COST_PER_1M": "5.5",
    }

    configured = Settings.from_env(environment)

    assert configured.app_name == "Test RAG"
    assert configured.app_environment == "test"
    assert configured.database_url == environment["DATABASE_URL"]
    assert configured.chat_api_key == "test-key"
    assert configured.chat_base_url == environment["CHAT_BASE_URL"]
    assert configured.chat_model == "chat-test"
    assert configured.embedding_model == "embedding-test"
    assert configured.embedding_dimension == 768
    assert configured.rerank_model == "rerank-test"
    assert configured.evaluation_judge_enabled is True
    assert configured.evaluation_judge_model == "judge-test"
    assert configured.model_input_cost_per_1m == 1.25
    assert configured.model_output_cost_per_1m == 5.5


def test_invalid_model_cost_is_rejected() -> None:
    with pytest.raises(ValueError, match="MODEL_INPUT_COST_PER_1M must be a number"):
        Settings.from_env({"MODEL_INPUT_COST_PER_1M": "not-a-number"})


def test_negative_model_cost_is_rejected() -> None:
    with pytest.raises(ValueError, match="must not be negative"):
        Settings.from_env({"MODEL_OUTPUT_COST_PER_1M": "-0.01"})


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_non_finite_model_cost_is_rejected(value: str) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        Settings.from_env({"MODEL_INPUT_COST_PER_1M": value})


@pytest.mark.parametrize("value", ["0", "-1", "not-an-integer"])
def test_invalid_embedding_dimension_is_rejected(value: str) -> None:
    with pytest.raises(
        ValueError, match="EMBEDDING_DIMENSION must be a positive integer"
    ):
        Settings.from_env({"EMBEDDING_DIMENSION": value})


def test_invalid_evaluation_judge_boolean_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="EVALUATION_JUDGE_ENABLED must be a boolean",
    ):
        Settings.from_env({"EVALUATION_JUDGE_ENABLED": "sometimes"})
