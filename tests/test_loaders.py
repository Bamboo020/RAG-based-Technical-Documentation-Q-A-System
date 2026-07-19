"""Unit tests for the T05 document loaders."""

from base64 import b64encode
from io import StringIO
import json
from pathlib import Path
from urllib.error import URLError

import pymupdf
import pytest

import app.services.loaders as loaders_module
from app.services.loaders import (
    GitHubReadmeLoader,
    LoaderError,
    LoaderFactory,
    MarkdownLoader,
    PDFLoader,
    ParsedDocument,
)


def make_pdf(*page_texts: str) -> bytes:
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_pdf_loader_extracts_text_by_one_based_page_number() -> None:
    parsed = PDFLoader().load(
        make_pdf("First page", "Second page"),
        source_name="guide.pdf",
    )

    assert isinstance(parsed, ParsedDocument)
    assert parsed.source_type == "pdf"
    assert parsed.source_name == "guide.pdf"
    assert parsed.text == "First page\n\nSecond page"
    assert [section.text for section in parsed.sections] == [
        "First page",
        "Second page",
    ]
    assert [section.page_number for section in parsed.sections] == [1, 2]
    assert all(section.heading is None for section in parsed.sections)


def test_pdf_loader_reports_invalid_files() -> None:
    with pytest.raises(LoaderError, match="Unable to open PDF"):
        PDFLoader().load(b"not a pdf")


def test_pdf_loader_rejects_pdf_without_extractable_text() -> None:
    with pytest.raises(
        LoaderError,
        match="PDF 'blank.pdf' does not contain extractable text",
    ):
        PDFLoader().load(make_pdf(""), source_name="blank.pdf")


def test_markdown_loader_recognizes_heading_levels_and_ignores_code_fences(
    tmp_path: Path,
) -> None:
    markdown_path = tmp_path / "guide.md"
    markdown_path.write_text(
        "Introduction\n\n# Install\nRun setup.\n\n"
        "## Linux\nUse Python.\n\n```md\n# Not a heading\n```\n",
        encoding="utf-8",
    )

    parsed = MarkdownLoader().load(markdown_path)

    assert parsed.source_type == "markdown"
    assert parsed.source_name == "guide.md"
    assert [section.heading for section in parsed.sections] == [None, "Install", "Linux"]
    assert [section.metadata["heading_level"] for section in parsed.sections] == [
        None,
        1,
        2,
    ]
    assert parsed.sections[2].metadata["heading_path"] == ["Install", "Linux"]
    assert "# Not a heading" in parsed.sections[2].text
    assert parsed.sections[1].metadata["start_line"] == 4


def test_example_markdown_file_can_be_loaded() -> None:
    sample = Path(__file__).parents[1] / "examples" / "sample.md"

    parsed = MarkdownLoader().load(sample)

    assert parsed.sections[0].heading == "RAG 快速入门"
    assert parsed.sections[-1].metadata["heading_level"] == 3


@pytest.mark.parametrize("content", [b"", b" \n\t\n"])
def test_markdown_loader_rejects_empty_content(content: bytes) -> None:
    with pytest.raises(LoaderError, match="Markdown 'empty.md' is empty"):
        MarkdownLoader().load(content, source_name="empty.md")


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = json.dumps(payload).encode()

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def test_github_loader_fetches_default_branch_readme_with_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, float]] = []
    readme = "# Project\n\nPublic documentation.\n"
    responses = iter(
        [
            FakeResponse({"default_branch": "trunk"}),
            FakeResponse(
                {
                    "path": "docs/README.md",
                    "encoding": "base64",
                    "content": b64encode(readme.encode()).decode(),
                    "html_url": "https://github.com/acme/widgets/blob/trunk/docs/README.md",
                    "download_url": "https://raw.githubusercontent.com/acme/widgets/trunk/docs/README.md",
                }
            ),
        ]
    )

    def fake_urlopen(request, timeout: float):
        calls.append((request.full_url, timeout))
        return next(responses)

    monkeypatch.setattr(loaders_module, "urlopen", fake_urlopen)

    parsed = GitHubReadmeLoader(timeout=2.5).load(
        "https://github.com/acme/widgets.git/"
    )

    assert parsed.source_type == "github_readme"
    assert parsed.source_name == "docs/README.md"
    assert parsed.text == readme
    assert calls == [
        ("https://api.github.com/repos/acme/widgets", 2.5),
        ("https://api.github.com/repos/acme/widgets/readme?ref=trunk", 2.5),
    ]
    metadata = parsed.sections[0].metadata
    assert metadata["repository_url"] == "https://github.com/acme/widgets"
    assert metadata["default_branch"] == "trunk"
    assert metadata["readme_path"] == "docs/README.md"
    assert metadata["readme_url"].endswith("/docs/README.md")
    assert metadata["readme_download_url"].startswith(
        "https://raw.githubusercontent.com/"
    )


@pytest.mark.parametrize(
    "repository_url",
    [
        "http://github.com/acme/widgets",
        "https://example.com/acme/widgets",
        "https://github.com/acme",
        "https://github.com/acme/widgets/issues",
    ],
)
def test_github_loader_rejects_invalid_repository_urls(repository_url: str) -> None:
    with pytest.raises(LoaderError):
        GitHubReadmeLoader().load(repository_url)


def test_github_loader_wraps_network_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_urlopen(_request, timeout: float):
        raise URLError("timed out")

    monkeypatch.setattr(loaders_module, "urlopen", fail_urlopen)

    with pytest.raises(LoaderError, match="Unable to reach GitHub"):
        GitHubReadmeLoader(timeout=1).load("https://github.com/acme/widgets")


def test_github_loader_sends_configured_token_without_exposing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = []

    def fake_urlopen(request, timeout: float):
        requests.append(request)
        return FakeResponse({"default_branch": "main"})

    monkeypatch.setattr(loaders_module, "urlopen", fake_urlopen)
    loader = GitHubReadmeLoader(token="secret-token")

    with pytest.raises(LoaderError, match="README response"):
        loader.load("https://github.com/acme/widgets")

    assert requests
    assert requests[0].get_header("Authorization") == "Bearer secret-token"


def test_github_loader_rejects_empty_readme(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses = iter(
        [
            FakeResponse({"default_branch": "main"}),
            FakeResponse(
                {
                    "path": "README.md",
                    "encoding": "base64",
                    "content": b64encode(b" \n").decode(),
                    "html_url": "https://github.com/acme/widgets/blob/main/README.md",
                    "download_url": "https://raw.githubusercontent.com/acme/widgets/main/README.md",
                }
            ),
        ]
    )

    monkeypatch.setattr(
        loaders_module,
        "urlopen",
        lambda _request, timeout: next(responses),
    )

    with pytest.raises(LoaderError, match="GitHub README 'README.md' is empty"):
        GitHubReadmeLoader().load("https://github.com/acme/widgets")


def test_loader_factory_returns_supported_loaders() -> None:
    assert isinstance(LoaderFactory.create("pdf"), PDFLoader)
    assert isinstance(LoaderFactory.get_loader("markdown"), MarkdownLoader)
    github_loader = LoaderFactory.create("github_readme", timeout=3)
    assert isinstance(github_loader, GitHubReadmeLoader)
    assert github_loader.timeout == 3

    with pytest.raises(LoaderError, match="Unsupported document source type"):
        LoaderFactory.create("text")


def test_stream_sources_must_return_bytes() -> None:
    with pytest.raises(LoaderError, match="must return bytes"):
        MarkdownLoader().load(StringIO("# text"))
