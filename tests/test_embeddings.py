"""Tests for batch embedding and application dimension checks."""

import asyncio
from types import SimpleNamespace

import pytest

from app.services import embeddings
from app.services.embeddings import (
    EmbeddingDimensionError,
    SentenceTransformerEmbeddingProvider,
    validate_embedding_setup,
)


class FakeEncoded:
    def __init__(self, values: list[list[float]]) -> None:
        self.values = values

    def tolist(self) -> list[list[float]]:
        return self.values


class FakeSentenceTransformer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], **kwargs: object) -> FakeEncoded:
        self.calls.append((texts, kwargs))
        return FakeEncoded(
            [[float(index), float(len(text)), 1.0] for index, text in enumerate(texts)]
        )


def test_sentence_transformer_provider_uses_configured_model_and_batches() -> None:
    model = FakeSentenceTransformer()
    requested_models: list[str] = []

    def model_factory(model_name: str) -> FakeSentenceTransformer:
        requested_models.append(model_name)
        return model

    provider = SentenceTransformerEmbeddingProvider(
        "embedding-from-env",
        batch_size=16,
        model_factory=model_factory,
    )

    vectors = provider.embed_batch(["alpha", "beta"])

    assert requested_models == ["embedding-from-env"]
    assert provider.dimension == 3
    assert vectors == [[0.0, 5.0, 1.0], [1.0, 4.0, 1.0]]
    assert model.calls == [
        (
            ["alpha", "beta"],
            {
                "batch_size": 16,
                "convert_to_numpy": True,
                "show_progress_bar": False,
            },
        )
    ]


def test_empty_embedding_batch_does_not_call_model() -> None:
    model = FakeSentenceTransformer()
    provider = SentenceTransformerEmbeddingProvider(
        "fake", model_factory=lambda _name: model
    )

    assert provider.embed_batch([]) == []
    assert model.calls == []


def test_long_inputs_are_windowed_and_mean_pooled_instead_of_truncated() -> None:
    vocabulary = {word: index for index, word in enumerate("a b c d e x".split(), 1)}
    reverse_vocabulary = {value: key for key, value in vocabulary.items()}

    class WindowTokenizer:
        def encode(self, text: str, **_kwargs: object) -> list[int]:
            return [vocabulary[word] for word in text.split()]

        def decode(self, token_ids: list[int], **_kwargs: object) -> str:
            return " ".join(reverse_vocabulary[token_id] for token_id in token_ids)

        def num_special_tokens_to_add(self, *, pair: bool = False) -> int:
            assert pair is False
            return 2

    class WindowModel:
        max_seq_length = 4
        tokenizer = WindowTokenizer()

        def __init__(self) -> None:
            self.encoded_texts: list[str] = []

        def get_embedding_dimension(self) -> int:
            return 2

        def encode(self, texts: list[str], **_kwargs: object) -> FakeEncoded:
            self.encoded_texts = texts
            return FakeEncoded(
                [
                    [float(len(text.split())), float(vocabulary[text.split()[0]])]
                    for text in texts
                ]
            )

    model = WindowModel()
    provider = SentenceTransformerEmbeddingProvider(
        "fake",
        model_factory=lambda _name: model,
    )

    vectors = provider.embed_batch(["a b c d e", "x"])

    assert model.encoded_texts == ["a b", "c d", "e", "x"]
    assert vectors[0] == pytest.approx([5 / 3, 3.0])
    assert vectors[1] == [1.0, 6.0]


def test_provider_rejects_inconsistent_vector_dimension() -> None:
    model = FakeSentenceTransformer()
    model.encode = lambda _texts, **_kwargs: FakeEncoded([[1.0, 2.0]])  # type: ignore[method-assign]
    provider = SentenceTransformerEmbeddingProvider(
        "fake", model_factory=lambda _name: model
    )

    with pytest.raises(EmbeddingDimensionError, match="dimension 2; expected 3"):
        provider.embed_batch(["text"])


def test_startup_check_compares_model_configuration_and_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = SimpleNamespace(dimension=3)
    monkeypatch.setattr(
        embeddings, "get_database_embedding_dimension", lambda _engine: 3
    )

    assert (
        validate_embedding_setup(
            object(), provider, configured_dimension=3  # type: ignore[arg-type]
        )
        == 3
    )

    with pytest.raises(
        EmbeddingDimensionError,
        match="model=3, configured=4, database=3",
    ):
        validate_embedding_setup(
            object(), provider, configured_dimension=4  # type: ignore[arg-type]
        )


def test_application_lifespan_runs_dimension_check_with_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app import main

    provider = SimpleNamespace(dimension=3)
    engine = object()
    calls: list[tuple[object, object, int]] = []
    monkeypatch.setattr(
        main,
        "settings",
        SimpleNamespace(
            embedding_model="fake-model",
            embedding_dimension=3,
            database_url="postgresql://configured",
        ),
    )
    monkeypatch.setattr(main, "get_embedding_provider", lambda _name: provider)
    monkeypatch.setattr(main, "get_engine", lambda: engine)
    readiness_calls: list[object] = []
    recovery_calls: list[object] = []
    monkeypatch.setattr(
        main,
        "database_readiness_checks",
        lambda actual_engine: readiness_calls.append(actual_engine),
    )
    monkeypatch.setattr(
        main,
        "fail_interrupted_document_imports",
        lambda actual_engine: recovery_calls.append(actual_engine),
    )
    monkeypatch.setattr(
        main,
        "validate_embedding_setup",
        lambda actual_engine, actual_provider, *, configured_dimension: calls.append(
            (actual_engine, actual_provider, configured_dimension)
        ),
    )

    async def run_lifespan() -> None:
        async with main.lifespan(main.app):
            assert main.app.state.embedding_provider is provider

    asyncio.run(run_lifespan())

    assert calls == [(engine, provider, 3)]
    assert readiness_calls == [engine]
    assert recovery_calls == [engine]


def test_provider_prefers_the_current_dimension_api() -> None:
    class CurrentModel(FakeSentenceTransformer):
        def get_embedding_dimension(self) -> int:
            return 4

        def get_sentence_embedding_dimension(self) -> int:
            raise AssertionError("deprecated method should not be called")

    provider = SentenceTransformerEmbeddingProvider(
        "fake",
        model_factory=lambda _name: CurrentModel(),
    )

    assert provider.dimension == 4
