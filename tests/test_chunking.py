"""Tests for T06 structure-aware tokenizer-based document chunking."""

from __future__ import annotations

import pytest

from app.services.chunking import (
    ChunkingConfig,
    StructureAwareTextSplitter,
    chunk_document,
)
from app.services.loaders import ParsedDocument, ParsedSection


class CharacterTokenizer:
    """A deterministic bilingual tokenizer substitute for unit tests."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[str]:
        assert add_special_tokens is False
        self.calls += 1
        return [character for character in text if not character.isspace()]


def parsed_document(*sections: ParsedSection) -> ParsedDocument:
    return ParsedDocument(
        text="\n\n".join(section.text for section in sections),
        source_type="markdown",
        source_name="guide.md",
        sections=list(sections),
    )


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(256, 32), (512, 64), (1024, 128)],
)
def test_all_supported_chunk_sizes_use_tokenizer_budget(
    chunk_size: int,
    overlap: int,
) -> None:
    tokenizer = CharacterTokenizer()
    section = ParsedSection(
        text=("中文技术说明。English technical sentence. " * (chunk_size // 5)),
        page_number=7,
        heading="混合语言",
        metadata={"start_line": 12},
    )

    chunks = chunk_document(
        parsed_document(section),
        tokenizer,
        chunk_size=chunk_size,
    )

    assert len(chunks) > 1
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(0 < chunk.token_count <= chunk_size for chunk in chunks)
    assert all(chunk.token_count == len(tokenizer.encode(chunk.content)) for chunk in chunks)
    assert all(chunk.chunk_size == chunk_size for chunk in chunks)
    assert all(chunk.overlap == overlap for chunk in chunks)
    assert all(chunk.page_number == 7 for chunk in chunks)
    assert all(chunk.heading == "混合语言" for chunk in chunks)
    assert all(chunk.metadata == {"start_line": 12} for chunk in chunks)
    assert tokenizer.calls > len(chunks)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(256, 32), (512, 64), (1024, 128)],
)
def test_all_supported_sizes_apply_configured_token_overlap(
    chunk_size: int,
    overlap: int,
) -> None:
    tokenizer = CharacterTokenizer()
    # Unique CJK characters make the overlap directly observable without relying
    # on a model download or an English whitespace heuristic.
    text = "".join(chr(0x4E00 + index) for index in range(chunk_size + 200))

    chunks = chunk_document(
        parsed_document(ParsedSection(text)),
        tokenizer,
        chunk_size=chunk_size,
    )

    assert chunks[0].content[-overlap:] == chunks[1].content[:overlap]
    assert tokenizer.encode(chunks[0].content[-overlap:]) == tokenizer.encode(
        chunks[1].content[:overlap]
    )


def test_headings_and_pages_are_hard_boundaries_with_stable_indexes() -> None:
    tokenizer = CharacterTokenizer()
    document = parsed_document(
        ParsedSection("First page paragraph.", page_number=1, heading="Intro"),
        ParsedSection("第二页内容。", page_number=2, heading="安装"),
    )

    chunks = StructureAwareTextSplitter(tokenizer, chunk_size=256).split(document)

    assert [chunk.content for chunk in chunks] == [
        "First page paragraph.",
        "第二页内容。",
    ]
    assert [(chunk.page_number, chunk.heading) for chunk in chunks] == [
        (1, "Intro"),
        (2, "安装"),
    ]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]


def test_paragraph_and_sentence_boundaries_are_preferred() -> None:
    tokenizer = CharacterTokenizer()
    first_paragraph = "a" * 180
    second_paragraph = "b" * 100
    sentence = "c" * 170 + "."
    section = ParsedSection(
        f"{first_paragraph}\n\n{second_paragraph}\n\n{sentence} Next sentence."
    )

    chunks = chunk_document(parsed_document(section), tokenizer, chunk_size=256)

    assert chunks[0].content == first_paragraph
    assert chunks[1].content.endswith(second_paragraph)
    assert chunks[-1].content.endswith("Next sentence.")
    assert all(chunk.content.strip() for chunk in chunks)


@pytest.mark.parametrize("text", ["超" * 700, "longword" * 100])
def test_oversized_single_paragraph_without_boundaries_is_split(text: str) -> None:
    tokenizer = CharacterTokenizer()

    chunks = chunk_document(
        parsed_document(ParsedSection(text, page_number=3, heading="Large")),
        tokenizer,
        chunk_size=256,
    )

    assert len(chunks) >= 3
    assert all(chunk.content for chunk in chunks)
    assert all(0 < chunk.token_count <= 256 for chunk in chunks)
    assert chunks[0].content == text[:256]
    assert chunks[-1].content.endswith(text[-1])


def test_empty_sections_do_not_create_chunks() -> None:
    tokenizer = CharacterTokenizer()
    document = parsed_document(
        ParsedSection(" \n\t", page_number=1),
        ParsedSection("Useful content.", page_number=2),
    )

    chunks = chunk_document(document, tokenizer, chunk_size=512)

    assert len(chunks) == 1
    assert chunks[0].content == "Useful content."
    assert chunks[0].chunk_index == 0


@pytest.mark.parametrize(
    ("chunk_size", "overlap", "message"),
    [
        (128, None, "Unsupported chunk size"),
        (256, 64, "requires overlap 32"),
    ],
)
def test_invalid_chunk_configuration_is_rejected(
    chunk_size: int,
    overlap: int | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        ChunkingConfig(chunk_size=chunk_size, overlap=overlap)
