"""Application configuration loaded from environment variables."""

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
import os


def _read_float(environment: Mapping[str, str], name: str) -> float:
    """Read a numeric setting while reporting the offending variable clearly."""

    raw_value = environment.get(name, "0")
    try:
        value = float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if value < 0:
        raise ValueError(f"{name} must not be negative")
    return value


def _read_positive_int(
    environment: Mapping[str, str], name: str, default: int
) -> int:
    """Read a positive integer setting with a clear validation error."""

    raw_value = environment.get(name, str(default))
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _read_bool(environment: Mapping[str, str], name: str, default: bool = False) -> bool:
    """Read a conventional boolean environment variable."""

    raw_value = environment.get(name, str(default)).strip().lower()
    if raw_value in {"1", "true", "yes", "on"}:
        return True
    if raw_value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


@dataclass(frozen=True, slots=True)
class Settings:
    """Configuration shared by the API and Streamlit processes."""

    app_name: str = field(
        default_factory=lambda: os.getenv("APP_NAME", "RAG 技术文档问答系统")
    )
    app_environment: str = field(
        default_factory=lambda: os.getenv("APP_ENVIRONMENT", "development")
    )
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", ""))
    chat_api_key: str = field(
        default_factory=lambda: os.getenv("CHAT_API_KEY", ""), repr=False
    )
    chat_base_url: str = field(
        default_factory=lambda: os.getenv("CHAT_BASE_URL", "")
    )
    chat_model: str = field(default_factory=lambda: os.getenv("CHAT_MODEL", ""))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "")
    )
    embedding_dimension: int = field(
        default_factory=lambda: _read_positive_int(
            os.environ, "EMBEDDING_DIMENSION", 384
        )
    )
    rerank_model: str = field(default_factory=lambda: os.getenv("RERANK_MODEL", ""))
    evaluation_dataset_path: str = field(
        default_factory=lambda: os.getenv(
            "EVALUATION_DATASET_PATH", "eval_data/questions.json"
        )
    )
    evaluation_judge_enabled: bool = field(
        default_factory=lambda: _read_bool(
            os.environ,
            "EVALUATION_JUDGE_ENABLED",
        )
    )
    evaluation_judge_model: str = field(
        default_factory=lambda: os.getenv("EVALUATION_JUDGE_MODEL", "")
    )
    model_input_cost_per_1m: float = field(
        default_factory=lambda: _read_float(os.environ, "MODEL_INPUT_COST_PER_1M")
    )
    model_output_cost_per_1m: float = field(
        default_factory=lambda: _read_float(os.environ, "MODEL_OUTPUT_COST_PER_1M")
    )

    @classmethod
    def from_env(cls, environment: Mapping[str, str] | None = None) -> "Settings":
        """Build settings from the process environment."""

        values = os.environ if environment is None else environment
        return cls(
            app_name=values.get("APP_NAME", "RAG 技术文档问答系统"),
            app_environment=values.get("APP_ENVIRONMENT", "development"),
            database_url=values.get("DATABASE_URL", ""),
            chat_api_key=values.get("CHAT_API_KEY", ""),
            chat_base_url=values.get("CHAT_BASE_URL", ""),
            chat_model=values.get("CHAT_MODEL", ""),
            embedding_model=values.get("EMBEDDING_MODEL", ""),
            embedding_dimension=_read_positive_int(
                values, "EMBEDDING_DIMENSION", 384
            ),
            rerank_model=values.get("RERANK_MODEL", ""),
            evaluation_dataset_path=values.get(
                "EVALUATION_DATASET_PATH", "eval_data/questions.json"
            ),
            evaluation_judge_enabled=_read_bool(
                values,
                "EVALUATION_JUDGE_ENABLED",
            ),
            evaluation_judge_model=values.get("EVALUATION_JUDGE_MODEL", ""),
            model_input_cost_per_1m=_read_float(
                values, "MODEL_INPUT_COST_PER_1M"
            ),
            model_output_cost_per_1m=_read_float(
                values, "MODEL_OUTPUT_COST_PER_1M"
            ),
        )


settings = Settings()
