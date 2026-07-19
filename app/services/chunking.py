"""Structure-aware, tokenizer-measured document chunking."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import re
from types import MappingProxyType
from typing import Any, Protocol

from app.services.loaders import ParsedDocument, ParsedSection


SUPPORTED_CHUNK_CONFIGS: Mapping[int, int] = MappingProxyType(
    {256: 32, 512: 64, 1024: 128}
)


class Tokenizer(Protocol):
    """The subset of a Hugging Face tokenizer used by the chunker."""

    def encode(
        self, text: str, *, add_special_tokens: bool = False
    ) -> Sequence[int]: ...


TokenizerLike = Tokenizer | Callable[[str], Sequence[int]]


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """One of the supported token budget and overlap pairs."""

    chunk_size: int = 512
    overlap: int | None = None

    def __post_init__(self) -> None:
        try:
            configured_overlap = SUPPORTED_CHUNK_CONFIGS[self.chunk_size]
        except KeyError as exc:
            supported = ", ".join(str(size) for size in SUPPORTED_CHUNK_CONFIGS)
            raise ValueError(
                f"Unsupported chunk size {self.chunk_size}; choose one of: {supported}"
            ) from exc

        if self.overlap is None:
            object.__setattr__(self, "overlap", configured_overlap)
        elif self.overlap != configured_overlap:
            raise ValueError(
                f"Chunk size {self.chunk_size} requires overlap {configured_overlap}"
            )


@dataclass(frozen=True, slots=True)
class TextChunk:
    """A tokenizer-sized text chunk with source-location metadata."""

    content: str
    token_count: int
    page_number: int | None
    heading: str | None
    chunk_index: int
    chunk_size: int
    overlap: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Expose a loader-compatible name without changing persisted content naming."""

        return self.content


_PARAGRAPH_BOUNDARY = re.compile(r"\n[ \t]*\n+")
_SENTENCE_BOUNDARY = re.compile(
    r"(?:[。！？；]+[”’\"'）】\]]*|[.!?;]+[\"'）)\]\}]*(?=\s|$))"
)


class StructureAwareTextSplitter:
    """Split parsed sections by headings, paragraphs, sentences, then token budget."""

    def __init__(
        self,
        tokenizer: TokenizerLike,
        *,
        chunk_size: int = 512,
        overlap: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.config = ChunkingConfig(chunk_size=chunk_size, overlap=overlap)

    @property
    def chunk_size(self) -> int:
        return self.config.chunk_size

    @property
    def overlap(self) -> int:
        # ChunkingConfig resolves None during validation.
        assert self.config.overlap is not None
        return self.config.overlap

    def count_tokens(self, text: str) -> int:
        """Estimate tokens with the embedding tokenizer, excluding model specials."""

        if not text:
            return 0

        encode = getattr(self.tokenizer, "encode", None)
        if encode is None:
            encoded = self.tokenizer(text)
        else:
            try:
                encoded = encode(
                    text,
                    add_special_tokens=False,
                    verbose=False,
                )
            except TypeError:
                try:
                    encoded = encode(text, add_special_tokens=False)
                except TypeError:
                    # Small test/adaptor tokenizers sometimes only accept the text.
                    encoded = encode(text)
        return len(encoded)

    def split_document(self, document: ParsedDocument) -> list[TextChunk]:
        """Split a parsed document while keeping section metadata and stable order."""

        chunks: list[TextChunk] = []
        for section in document.sections:
            for content in self._split_section(section):
                chunks.append(
                    TextChunk(
                        content=content,
                        token_count=self.count_tokens(content),
                        page_number=section.page_number,
                        heading=section.heading,
                        chunk_index=len(chunks),
                        chunk_size=self.chunk_size,
                        overlap=self.overlap,
                        metadata=dict(section.metadata),
                    )
                )
        return chunks

    def split(self, document: ParsedDocument) -> list[TextChunk]:
        """Alias for ``split_document`` for a concise service interface."""

        return self.split_document(document)

    def _split_section(self, section: ParsedSection) -> list[str]:
        text = section.text.strip()
        if not text:
            return []

        paragraph_boundaries = [
            match.start() for match in _PARAGRAPH_BOUNDARY.finditer(text)
        ]
        sentence_boundaries = [
            match.end() for match in _SENTENCE_BOUNDARY.finditer(text)
        ]
        all_boundaries = sorted(set(paragraph_boundaries + sentence_boundaries))

        chunks: list[str] = []
        start = 0
        text_length = len(text)
        while start < text_length:
            maximum_end = self._maximum_fitting_end(text, start)
            if maximum_end >= text_length:
                end = text_length
            else:
                end = self._preferred_end(
                    text,
                    start,
                    maximum_end,
                    paragraph_boundaries,
                    sentence_boundaries,
                )

            content = text[start:end].strip()
            if not content:
                # Whitespace cannot become a chunk and must not stop forward progress.
                start = max(end, start + 1)
                continue

            chunks.append(content)
            if end >= text_length:
                break

            next_start = self._overlap_start(text, start, end)
            next_start = self._align_start(next_start, end, all_boundaries, text)
            if next_start <= start:
                next_start = end
            start = next_start

        return chunks

    def _maximum_fitting_end(self, text: str, start: int) -> int:
        """Find the largest character prefix that remains within the token budget."""

        if self.count_tokens(text[start:]) <= self.chunk_size:
            return len(text)

        low = start + 1
        high = len(text)
        best = start
        while low <= high:
            middle = (low + high) // 2
            if self.count_tokens(text[start:middle].strip()) <= self.chunk_size:
                best = middle
                low = middle + 1
            else:
                high = middle - 1

        if best == start:
            raise ValueError(
                "Tokenizer produced more tokens for one character than the chunk size"
            )
        return best

    def _preferred_end(
        self,
        text: str,
        start: int,
        maximum_end: int,
        paragraph_boundaries: list[int],
        sentence_boundaries: list[int],
    ) -> int:
        """Prefer the strongest available boundary without emitting blank text."""

        for boundaries in (paragraph_boundaries, sentence_boundaries):
            candidates = [
                boundary
                for boundary in boundaries
                if start < boundary <= maximum_end
                and text[start:boundary].strip()
            ]
            if candidates:
                return candidates[-1]
        return maximum_end

    def _overlap_start(self, text: str, start: int, end: int) -> int:
        """Find a suffix of at most the configured overlap token count."""

        low = start + 1
        high = end
        best = end
        while low <= high:
            middle = (low + high) // 2
            token_count = self.count_tokens(text[middle:end].strip())
            if token_count <= self.overlap:
                best = middle
                high = middle - 1
            else:
                low = middle + 1
        return best

    @staticmethod
    def _align_start(
        start: int,
        end: int,
        boundaries: list[int],
        text: str,
    ) -> int:
        """Avoid beginning an overlap in the middle of a sentence or English word."""

        for boundary in boundaries:
            if start <= boundary < end:
                return boundary

        whitespace = re.search(r"\s+", text[start:end])
        if whitespace:
            return start + whitespace.end()
        return start


def chunk_document(
    document: ParsedDocument,
    tokenizer: TokenizerLike,
    *,
    chunk_size: int = 512,
    overlap: int | None = None,
) -> list[TextChunk]:
    """Convenience function for one-off document chunking."""

    return StructureAwareTextSplitter(
        tokenizer,
        chunk_size=chunk_size,
        overlap=overlap,
    ).split_document(document)


__all__ = [
    "ChunkingConfig",
    "SUPPORTED_CHUNK_CONFIGS",
    "StructureAwareTextSplitter",
    "TextChunk",
    "Tokenizer",
    "TokenizerLike",
    "chunk_document",
]
