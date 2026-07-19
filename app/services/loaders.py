"""Document loaders with a shared parsed-document result."""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, BinaryIO, Literal, TypeAlias
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlparse
from urllib.request import Request, urlopen

import pymupdf


SourceType: TypeAlias = Literal["pdf", "markdown", "github_readme"]
FileSource: TypeAlias = str | Path | bytes | bytearray | BinaryIO


class LoaderError(ValueError):
    """Raised when a document source cannot be loaded or parsed."""


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """A source-locatable section of a parsed document."""

    text: str
    page_number: int | None = None
    heading: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Normalized output shared by every document loader."""

    text: str
    source_type: SourceType
    source_name: str
    sections: list[ParsedSection]


def _read_file_source(
    source: FileSource,
    *,
    default_name: str,
) -> tuple[bytes, str]:
    """Read a path, byte sequence, or binary stream and derive its name."""

    if isinstance(source, (str, Path)):
        path = Path(source)
        try:
            return path.read_bytes(), path.name
        except OSError as exc:
            raise LoaderError(f"Unable to read document '{path}': {exc}") from exc

    if isinstance(source, (bytes, bytearray)):
        return bytes(source), default_name

    try:
        content = source.read()
    except (AttributeError, OSError) as exc:
        raise LoaderError("Document source must be a path, bytes, or binary stream") from exc

    if not isinstance(content, bytes):
        raise LoaderError("Document stream must return bytes")

    stream_name = getattr(source, "name", default_name)
    return content, Path(str(stream_name)).name


class PDFLoader:
    """Extract text from a text-based PDF one page at a time with PyMuPDF."""

    source_type: SourceType = "pdf"

    def load(
        self,
        source: FileSource,
        *,
        source_name: str | None = None,
    ) -> ParsedDocument:
        content, derived_name = _read_file_source(source, default_name="document.pdf")
        name = source_name or derived_name

        try:
            document = pymupdf.open(stream=content, filetype="pdf")
        except (RuntimeError, TypeError, ValueError) as exc:
            raise LoaderError(f"Unable to open PDF '{name}': {exc}") from exc

        sections: list[ParsedSection] = []
        try:
            for index, page in enumerate(document):
                sections.append(
                    ParsedSection(
                        text=page.get_text("text").strip(),
                        page_number=index + 1,
                    )
                )
        except (RuntimeError, ValueError) as exc:
            raise LoaderError(f"Unable to extract text from PDF '{name}': {exc}") from exc
        finally:
            document.close()

        if not any(section.text for section in sections):
            raise LoaderError(f"PDF '{name}' does not contain extractable text")

        return ParsedDocument(
            text="\n\n".join(section.text for section in sections),
            source_type=self.source_type,
            source_name=name,
            sections=sections,
        )


_ATX_HEADING = re.compile(
    r"^ {0,3}(?P<marks>#{1,6})(?:[ \t]+|$)(?P<title>.*?)[ \t]*#*[ \t]*$"
)
_FENCE = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})")


class MarkdownLoader:
    """Read UTF-8 Markdown and split it into ATX-heading sections."""

    source_type: SourceType = "markdown"

    def load(
        self,
        source: FileSource,
        *,
        source_name: str | None = None,
    ) -> ParsedDocument:
        content, derived_name = _read_file_source(source, default_name="document.md")
        name = source_name or derived_name
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise LoaderError(f"Markdown '{name}' must be UTF-8 encoded") from exc

        return self.parse(text, source_name=name)

    def parse(
        self,
        text: str,
        *,
        source_name: str = "document.md",
        section_metadata: Mapping[str, Any] | None = None,
    ) -> ParsedDocument:
        """Parse already-decoded Markdown, preserving heading hierarchy and lines."""

        if not text.strip():
            raise LoaderError(f"Markdown '{source_name}' is empty")

        lines = text.splitlines()
        sections: list[ParsedSection] = []
        body: list[str] = []
        heading: str | None = None
        heading_level: int | None = None
        heading_path: list[str] = []
        body_start_line = 1
        fence_marker: str | None = None
        common_metadata = dict(section_metadata or {})

        def append_section(end_line: int) -> None:
            section_text = "\n".join(body).strip()
            if not section_text and heading is None:
                return

            metadata = {
                **common_metadata,
                "start_line": body_start_line,
                "end_line": max(body_start_line, end_line),
                "heading_level": heading_level,
                "heading_path": list(heading_path),
            }
            sections.append(
                ParsedSection(
                    text=section_text,
                    heading=heading,
                    metadata=metadata,
                )
            )

        for line_number, line in enumerate(lines, start=1):
            fence_match = _FENCE.match(line)
            if fence_match:
                marker = fence_match.group("marker")
                if fence_marker is None:
                    fence_marker = marker
                elif marker[0] == fence_marker[0] and len(marker) >= len(fence_marker):
                    fence_marker = None
                body.append(line)
                continue

            heading_match = None if fence_marker else _ATX_HEADING.match(line)
            if heading_match:
                append_section(line_number - 1)
                level = len(heading_match.group("marks"))
                title = heading_match.group("title").strip()
                heading_path = heading_path[: level - 1]
                heading_path.append(title)
                heading = title
                heading_level = level
                body = []
                body_start_line = line_number + 1
                continue

            body.append(line)

        append_section(len(lines))

        return ParsedDocument(
            text=text,
            source_type=self.source_type,
            source_name=source_name,
            sections=sections,
        )


_GITHUB_COMPONENT = re.compile(r"^[A-Za-z0-9_.-]+$")


class GitHubReadmeLoader:
    """Load the README from the default branch of a public GitHub repository."""

    source_type: SourceType = "github_readme"

    def __init__(self, timeout: float = 10.0, token: str | None = None) -> None:
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        self.timeout = timeout
        selected_token = os.getenv("GITHUB_TOKEN", "") if token is None else token
        self.token = selected_token.strip() or None

    def load(self, repository_url: str) -> ParsedDocument:
        owner, repository, normalized_url = self._parse_repository_url(repository_url)
        repository_api_url = (
            f"https://api.github.com/repos/{quote(owner)}/{quote(repository)}"
        )
        repository_data = self._request_json(repository_api_url)
        default_branch = repository_data.get("default_branch")
        if not isinstance(default_branch, str) or not default_branch:
            raise LoaderError("GitHub repository response did not include a default branch")

        readme_api_url = f"{repository_api_url}/readme?ref={quote(default_branch)}"
        readme_data = self._request_json(readme_api_url)
        readme_path = readme_data.get("path")
        encoded_content = readme_data.get("content")
        if not isinstance(readme_path, str) or not isinstance(encoded_content, str):
            raise LoaderError("GitHub README response did not include its path and content")
        if readme_data.get("encoding") != "base64":
            raise LoaderError("GitHub README response used an unsupported encoding")

        try:
            compact_content = "".join(encoded_content.split())
            markdown = b64decode(compact_content, validate=True).decode("utf-8-sig")
        except (ValueError, UnicodeDecodeError) as exc:
            raise LoaderError("GitHub README content is not valid base64 UTF-8 text") from exc

        if not markdown.strip():
            raise LoaderError(f"GitHub README '{readme_path}' is empty")

        readme_url = readme_data.get("html_url")
        download_url = readme_data.get("download_url")
        metadata = {
            "repository_url": normalized_url,
            "default_branch": default_branch,
            "readme_path": readme_path,
            "readme_url": readme_url,
            "readme_download_url": download_url,
        }
        parsed = MarkdownLoader().parse(
            markdown,
            source_name=readme_path,
            section_metadata=metadata,
        )
        return ParsedDocument(
            text=parsed.text,
            source_type=self.source_type,
            source_name=parsed.source_name,
            sections=parsed.sections,
        )

    @classmethod
    def normalize_repository_url(cls, repository_url: str) -> str:
        """Validate a public repository URL and return its canonical form."""

        return cls._parse_repository_url(repository_url)[2]

    @staticmethod
    def _parse_repository_url(repository_url: str) -> tuple[str, str, str]:
        try:
            parsed = urlparse(repository_url)
        except ValueError as exc:
            raise LoaderError("Invalid GitHub repository URL") from exc

        if parsed.scheme != "https" or parsed.hostname not in {"github.com", "www.github.com"}:
            raise LoaderError("Repository URL must be an HTTPS github.com URL")
        if parsed.username or parsed.password or parsed.port or parsed.query or parsed.fragment:
            raise LoaderError("Invalid GitHub repository URL")

        parts = [part for part in parsed.path.strip("/").split("/") if part]
        if len(parts) != 2:
            raise LoaderError("GitHub repository URL must identify an owner and repository")
        owner, repository = parts
        if repository.endswith(".git"):
            repository = repository[:-4]
        if not repository or not all(_GITHUB_COMPONENT.fullmatch(part) for part in (owner, repository)):
            raise LoaderError("Invalid GitHub repository owner or name")

        return owner, repository, f"https://github.com/{owner}/{repository}"

    def _request_json(self, url: str) -> dict[str, Any]:
        headers = {
            "Accept": "application/vnd.github+json",
            "User-Agent": "rag-tech-docs",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token is not None:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = response.read()
        except HTTPError as exc:
            if exc.code == 404:
                message = "GitHub repository or README was not found"
            elif exc.code == 403:
                message = "GitHub API rejected the request or its rate limit was exceeded"
            else:
                message = f"GitHub API returned HTTP {exc.code}"
            raise LoaderError(message) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise LoaderError(f"Unable to reach GitHub: {exc}") from exc

        try:
            result = json.loads(payload)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise LoaderError("GitHub API returned an invalid JSON response") from exc
        if not isinstance(result, dict):
            raise LoaderError("GitHub API returned an unexpected response")
        return result


class LoaderFactory:
    """Create a loader for one of the supported document source types."""

    _LOADERS = {
        "pdf": PDFLoader,
        "markdown": MarkdownLoader,
        "md": MarkdownLoader,
        "github_readme": GitHubReadmeLoader,
        "github-readme": GitHubReadmeLoader,
    }

    @classmethod
    def create(cls, source_type: str, **kwargs: Any) -> PDFLoader | MarkdownLoader | GitHubReadmeLoader:
        normalized_type = source_type.strip().lower()
        try:
            loader_class = cls._LOADERS[normalized_type]
        except KeyError as exc:
            supported = ", ".join(("pdf", "markdown", "github_readme"))
            raise LoaderError(
                f"Unsupported document source type '{source_type}'. Supported types: {supported}"
            ) from exc
        return loader_class(**kwargs)

    get_loader = create


__all__ = [
    "GitHubReadmeLoader",
    "LoaderError",
    "LoaderFactory",
    "MarkdownLoader",
    "PDFLoader",
    "ParsedDocument",
    "ParsedSection",
]
