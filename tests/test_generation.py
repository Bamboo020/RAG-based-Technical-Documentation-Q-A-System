"""Tests for T11 grounded answer generation and citation validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from app.repositories.chunks import VectorSearchResult
from app.services.generation import (
    AnswerGenerationService,
    OpenAICompatibleChatProvider,
    REFUSAL_ANSWER,
)


class FakeChatProvider:
    """Return deterministic structured output without making a network call."""

    def __init__(self, response: Mapping[str, Any]) -> None:
        self.response = response
        self.calls: list[list[dict[str, str]]] = []

    def generate_structured(
        self, messages: Sequence[Mapping[str, str]]
    ) -> Mapping[str, Any]:
        self.calls.append([dict(message) for message in messages])
        return self.response


def make_chunk(
    content: str = "Alembic migrations are applied with alembic upgrade head.",
) -> VectorSearchResult:
    return VectorSearchResult(
        chunk_id=uuid4(),
        document_id=uuid4(),
        content=content,
        page_number=7,
        heading="Database migrations",
        vector_score=0.93,
        document_name="operations.md",
    )


def test_generates_structured_answer_and_enriches_valid_citation() -> None:
    chunk = make_chunk()
    provider = FakeChatProvider(
        {
            "answer": "Run `alembic upgrade head`.",
            "claims": [
                {
                    "text": "The migration command applies migrations.",
                    "citation_chunk_ids": [str(chunk.chunk_id)],
                }
            ],
            "citations": [
                {
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "alembic upgrade head",
                }
            ],
            "insufficient_context": False,
        }
    )

    result = AnswerGenerationService(provider).generate(
        question="  How do I apply migrations?  ",
        retrieved_chunks=[chunk],
    )

    assert result.answer == "Run `alembic upgrade head`."
    assert result.insufficient_context is False
    assert result.claims[0].citation_chunk_ids == [chunk.chunk_id]
    assert result.citations[0].model_dump() == {
        "chunk_id": chunk.chunk_id,
        "quote": "alembic upgrade head",
        "document_name": "operations.md",
        "page_number": 7,
        "heading": "Database migrations",
    }
    assert result.citation_validity == 1.0
    assert result.citation_coverage == 1.0
    assert result.grounding_score == 1.0

    prompt_payload = json.loads(provider.calls[0][1]["content"])
    assert prompt_payload == {
        "question": "How do I apply migrations?",
        "retrieved_chunks": [
            {"chunk_id": str(chunk.chunk_id), "content": chunk.content}
        ],
    }


def test_removes_fabricated_citations_and_uncovered_claims() -> None:
    chunk = make_chunk()
    fabricated_chunk_id = uuid4()
    provider = FakeChatProvider(
        {
            "answer": "Apply migrations, then restart every server in the fleet.",
            "claims": [
                {
                    "text": "Alembic applies the migrations.",
                    "citation_chunk_ids": [str(chunk.chunk_id)],
                },
                {
                    "text": "Every server must be restarted.",
                    "citation_chunk_ids": [str(fabricated_chunk_id)],
                },
            ],
            "citations": [
                {
                    "chunk_id": str(chunk.chunk_id),
                    "quote": "alembic upgrade head",
                },
                {
                    "chunk_id": str(fabricated_chunk_id),
                    "quote": "restart every server",
                },
            ],
            "insufficient_context": False,
        }
    )

    result = AnswerGenerationService(provider).generate(
        question="How do I migrate?",
        retrieved_chunks=[chunk],
    )

    assert [citation.chunk_id for citation in result.citations] == [chunk.chunk_id]
    assert [claim.text for claim in result.claims] == [
        "Alembic applies the migrations."
    ]
    assert result.citation_validity == 0.5
    assert result.citation_coverage == 0.5
    assert result.grounding_score == 0.25


def test_refuses_when_quote_is_not_present_in_retrieved_chunk() -> None:
    chunk = make_chunk()
    provider = FakeChatProvider(
        {
            "answer": "Invented answer",
            "claims": [
                {
                    "text": "Invented claim",
                    "citation_chunk_ids": [str(chunk.chunk_id)],
                }
            ],
            "citations": [
                {"chunk_id": str(chunk.chunk_id), "quote": "not in the chunk"}
            ],
            "insufficient_context": False,
        }
    )

    result = AnswerGenerationService(provider).generate(
        question="Question",
        retrieved_chunks=[chunk],
    )

    assert result.answer == REFUSAL_ANSWER
    assert result.insufficient_context is True
    assert result.claims == []
    assert result.citations == []
    assert result.grounding_score == 0.0


def test_empty_context_refuses_without_calling_chat_provider() -> None:
    provider = FakeChatProvider({})

    result = AnswerGenerationService(provider).generate(
        question="Question",
        retrieved_chunks=[],
    )

    assert result.answer == REFUSAL_ANSWER
    assert result.insufficient_context is True
    assert provider.calls == []


def test_honors_model_insufficient_context_response() -> None:
    provider = FakeChatProvider(
        {
            "answer": "",
            "claims": [],
            "citations": [],
            "insufficient_context": True,
        }
    )

    result = AnswerGenerationService(provider).generate(
        question="Question",
        retrieved_chunks=[make_chunk()],
    )

    assert result.answer == REFUSAL_ANSWER
    assert result.insufficient_context is True
    assert result.citations == []


def test_openai_compatible_provider_requests_and_decodes_json_object() -> None:
    calls: list[dict[str, Any]] = []
    completion = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(
                        {
                            "answer": "answer",
                            "claims": [],
                            "citations": [],
                            "insufficient_context": True,
                        }
                    )
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=42, completion_tokens=9),
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: calls.append(kwargs) or completion
            )
        )
    )
    provider = OpenAICompatibleChatProvider(
        api_key="test-key",
        base_url="https://chat.example.test/v1",
        model="chat-test",
        client=client,
    )
    messages = [{"role": "user", "content": "question"}]

    result = provider.generate_structured(messages)

    assert result["answer"] == "answer"
    assert calls == [
        {
            "model": "chat-test",
            "messages": messages,
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
    ]

    with_usage = provider.generate_structured_with_usage(messages)

    assert with_usage.payload["answer"] == "answer"
    assert with_usage.usage.input_tokens == 42
    assert with_usage.usage.output_tokens == 9
    assert len(calls) == 2
