from __future__ import annotations

from types import SimpleNamespace

import pytest

from scripts.reembed_chunks import reembed_chunks


class FakeScalarResult:
    def __init__(self, values):
        self.values = values

    def all(self):
        return self.values


class FakeSession:
    def __init__(self, chunks) -> None:
        self.chunks = chunks
        self.committed = False
        self.rolled_back = False

    def scalars(self, _statement):
        return FakeScalarResult(self.chunks)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


def test_reembed_chunks_updates_in_batches_and_commits() -> None:
    chunks = [
        SimpleNamespace(content="one", embedding=[0.0, 0.0]),
        SimpleNamespace(content="two", embedding=[0.0, 0.0]),
        SimpleNamespace(content="three", embedding=[0.0, 0.0]),
    ]
    db = FakeSession(chunks)
    batches: list[list[str]] = []

    class Provider:
        dimension = 2

        def embed_batch(self, texts):
            batches.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]

    count = reembed_chunks(db, Provider(), batch_size=2)  # type: ignore[arg-type]

    assert count == 3
    assert batches == [["one", "two"], ["three"]]
    assert chunks[0].embedding == [3.0, 1.0]
    assert chunks[2].embedding == [5.0, 1.0]
    assert db.committed is True
    assert db.rolled_back is False


def test_reembed_chunks_rolls_back_on_embedding_failure() -> None:
    chunks = [SimpleNamespace(content="one", embedding=[0.0, 0.0])]
    db = FakeSession(chunks)

    class Provider:
        dimension = 2

        def embed_batch(self, _texts):
            raise RuntimeError("embedding failed")

    with pytest.raises(RuntimeError, match="embedding failed"):
        reembed_chunks(db, Provider())  # type: ignore[arg-type]

    assert db.committed is False
    assert db.rolled_back is True
