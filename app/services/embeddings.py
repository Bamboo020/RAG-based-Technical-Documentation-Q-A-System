"""Sentence-transformers embeddings and vector-dimension validation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
import math
from typing import Any, Protocol

from sqlalchemy import Engine, inspect

from app.config import settings


class EmbeddingDimensionError(ValueError):
    """Raised when a model, generated vector, or database dimension differs."""


class EmbeddingProvider(Protocol):
    """Interface used by chunk persistence without coupling tests to a model."""

    @property
    def dimension(self) -> int: ...

    @property
    def tokenizer(self) -> Any: ...

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]: ...


class SentenceTransformerEmbeddingProvider:
    """Generate batches of dense vectors with a sentence-transformers model."""

    def __init__(
        self,
        model_name: str,
        *,
        batch_size: int = 32,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("EMBEDDING_MODEL must be configured")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if model_factory is None:
            from sentence_transformers import SentenceTransformer

            model_factory = SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self._model = model_factory(model_name)
        dimension_getter = getattr(self._model, "get_embedding_dimension", None)
        if not callable(dimension_getter):
            dimension_getter = getattr(
                self._model,
                "get_sentence_embedding_dimension",
                None,
            )
        dimension = dimension_getter() if callable(dimension_getter) else None
        if not isinstance(dimension, int) or dimension <= 0:
            raise EmbeddingDimensionError(
                f"Embedding model {model_name!r} did not report a valid dimension"
            )
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        """Return the single vector dimension reported by the loaded model."""

        return self._dimension

    @property
    def tokenizer(self) -> Any:
        """Expose the matching tokenizer used to measure chunk token budgets."""

        return self._model.tokenizer

    def embed_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed all texts in one model batch and return plain Python vectors."""

        input_texts = list(texts)
        if not input_texts:
            return []
        if any(not isinstance(text, str) for text in input_texts):
            raise TypeError("All embedding inputs must be strings")

        expanded_texts, input_ranges = self._expand_long_inputs(input_texts)
        encoded = self._model.encode(
            expanded_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        raw_vectors = encoded.tolist() if hasattr(encoded, "tolist") else encoded
        window_vectors = [[float(value) for value in vector] for vector in raw_vectors]
        validate_vectors(
            window_vectors,
            expected_count=len(expanded_texts),
            expected_dimension=self.dimension,
        )
        vectors: list[list[float]] = []
        for start, end in input_ranges:
            grouped = window_vectors[start:end]
            if len(grouped) == 1:
                vectors.append(grouped[0])
                continue
            vectors.append(
                [
                    sum(vector[dimension] for vector in grouped) / len(grouped)
                    for dimension in range(self.dimension)
                ]
            )
        validate_vectors(
            vectors,
            expected_count=len(input_texts),
            expected_dimension=self.dimension,
        )
        return vectors

    def _expand_long_inputs(
        self,
        texts: list[str],
    ) -> tuple[list[str], list[tuple[int, int]]]:
        """Split inputs that exceed the model limit and retain aggregation ranges."""

        maximum_length = getattr(self._model, "max_seq_length", None)
        tokenizer = getattr(self._model, "tokenizer", None)
        encode = getattr(tokenizer, "encode", None)
        decode = getattr(tokenizer, "decode", None)
        if (
            not isinstance(maximum_length, int)
            or maximum_length <= 0
            or not callable(encode)
            or not callable(decode)
        ):
            return texts, [(index, index + 1) for index in range(len(texts))]

        special_token_getter = getattr(tokenizer, "num_special_tokens_to_add", None)
        special_tokens = 0
        if callable(special_token_getter):
            try:
                special_tokens = int(special_token_getter(pair=False))
            except TypeError:
                special_tokens = int(special_token_getter())
        content_budget = maximum_length - max(special_tokens, 0)
        if content_budget <= 0:
            raise ValueError("Embedding model has no usable content-token budget")

        expanded: list[str] = []
        ranges: list[tuple[int, int]] = []
        for text in texts:
            try:
                token_ids = list(
                    encode(text, add_special_tokens=False, verbose=False)
                )
            except TypeError:
                try:
                    token_ids = list(encode(text, add_special_tokens=False))
                except TypeError:
                    token_ids = list(encode(text))
            start = len(expanded)
            if len(token_ids) <= content_budget:
                expanded.append(text)
            else:
                for offset in range(0, len(token_ids), content_budget):
                    window_ids = token_ids[offset : offset + content_budget]
                    try:
                        window = decode(
                            window_ids,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )
                    except TypeError:
                        window = decode(window_ids)
                    expanded.append(str(window))
            ranges.append((start, len(expanded)))
        return expanded, ranges


def validate_vectors(
    vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimension: int,
) -> None:
    """Validate batch cardinality, common dimension, and numeric finiteness."""

    if len(vectors) != expected_count:
        raise EmbeddingDimensionError(
            f"Embedding provider returned {len(vectors)} vectors for "
            f"{expected_count} texts"
        )
    for index, vector in enumerate(vectors):
        if len(vector) != expected_dimension:
            raise EmbeddingDimensionError(
                f"Embedding at index {index} has dimension {len(vector)}; "
                f"expected {expected_dimension}"
            )
        if any(not math.isfinite(float(value)) for value in vector):
            raise ValueError(f"Embedding at index {index} contains a non-finite value")


def get_database_embedding_dimension(engine: Engine) -> int:
    """Read the actual pgvector dimension declared for ``chunks.embedding``."""

    try:
        columns = inspect(engine).get_columns("chunks")
    except Exception as exc:
        raise RuntimeError("Could not inspect chunks.embedding dimension") from exc

    embedding_column = next(
        (column for column in columns if column["name"] == "embedding"), None
    )
    if embedding_column is None:
        raise RuntimeError("Database table chunks has no embedding column")
    dimension = getattr(embedding_column["type"], "dim", None)
    if not isinstance(dimension, int) or dimension <= 0:
        raise RuntimeError(
            "Database column chunks.embedding must declare a fixed vector dimension"
        )
    return dimension


def validate_embedding_setup(
    engine: Engine,
    provider: EmbeddingProvider,
    *,
    configured_dimension: int,
) -> int:
    """Fail startup unless model, configuration, and database dimensions agree."""

    database_dimension = get_database_embedding_dimension(engine)
    dimensions = {
        "model": provider.dimension,
        "configured": configured_dimension,
        "database": database_dimension,
    }
    if len(set(dimensions.values())) != 1:
        details = ", ".join(f"{name}={value}" for name, value in dimensions.items())
        raise EmbeddingDimensionError(f"Embedding dimension mismatch: {details}")
    return database_dimension


@lru_cache(maxsize=4)
def get_embedding_provider(model_name: str | None = None) -> EmbeddingProvider:
    """Return a process-wide provider for the configured embedding model."""

    selected_model = settings.embedding_model if model_name is None else model_name
    return SentenceTransformerEmbeddingProvider(selected_model)


__all__ = [
    "EmbeddingDimensionError",
    "EmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
    "get_database_embedding_dimension",
    "get_embedding_provider",
    "validate_embedding_setup",
    "validate_vectors",
]
