"""Tests for the checked-in evaluation dataset and its validator."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from scripts import bootstrap_evaluation
from scripts.validate_eval_data import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    REQUIRED_TAGS,
    load_and_validate_dataset,
    main,
    validate_dataset,
)
from scripts.bootstrap_evaluation import rewrite_dataset_knowledge_base_id


def test_checked_in_evaluation_dataset_is_valid_and_covers_required_tags() -> None:
    cases = load_and_validate_dataset()

    assert len(cases) >= 20
    assert REQUIRED_TAGS <= {tag for case in cases for tag in case["tags"]}
    assert all(case["expected_sources"] == [] for case in cases if "unanswerable" in case["tags"])


def test_validator_reports_duplicate_ids() -> None:
    cases = deepcopy(load_and_validate_dataset())
    cases[1]["id"] = cases[0]["id"]

    with pytest.raises(DatasetValidationError, match="duplicates 'eval-001'"):
        validate_dataset(cases)


def test_validator_checks_optional_source_fields() -> None:
    cases = deepcopy(load_and_validate_dataset())
    cases[0]["expected_sources"][0]["page_number"] = 0
    cases[0]["expected_sources"][0]["heading"] = ""
    cases[0]["expected_sources"][0]["keywords"] = []

    with pytest.raises(DatasetValidationError) as error:
        validate_dataset(cases)

    assert "page_number must be a positive integer" in str(error.value)
    assert "heading must be a non-empty string" in str(error.value)
    assert "keywords must be a non-empty array" in str(error.value)


def test_validator_enforces_answerability_source_rules() -> None:
    cases = deepcopy(load_and_validate_dataset())
    cases[0]["expected_sources"] = []
    cases[-1]["expected_sources"] = [{"document_name": "README.md"}]

    with pytest.raises(DatasetValidationError) as error:
        validate_dataset(cases)

    assert "must not be empty for answerable cases" in str(error.value)
    assert "must be empty for unanswerable cases" in str(error.value)


def test_cli_validates_default_dataset(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main([str(DEFAULT_DATASET_PATH)])

    assert exit_code == 0
    assert "Validated 24 evaluation cases" in capsys.readouterr().out


def test_bootstrap_rewrites_every_case_to_the_created_knowledge_base() -> None:
    cases = load_and_validate_dataset()

    rewritten = rewrite_dataset_knowledge_base_id(
        cases,
        "00000000-0000-4000-8000-000000000099",
    )

    assert all(
        case["knowledge_base_id"] == "00000000-0000-4000-8000-000000000099"
        for case in rewritten
    )
    assert cases[0]["knowledge_base_id"] != rewritten[0]["knowledge_base_id"]


def test_bootstrap_does_not_access_orm_objects_after_session_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ExpiringEntity:
        def __init__(self, entity_id: str) -> None:
            self.entity_id = entity_id
            self.expired = False

        @property
        def id(self) -> str:
            if self.expired:
                raise RuntimeError("detached ORM object accessed")
            return self.entity_id

    user = ExpiringEntity("00000000-0000-4000-8000-000000000001")
    knowledge_base = ExpiringEntity("00000000-0000-4000-8000-000000000002")

    class FakeSessionContext:
        def __enter__(self):
            return object()

        def __exit__(self, *args):
            user.expired = True
            knowledge_base.expired = True

    template = tmp_path / "questions.json"
    output = tmp_path / "nested" / "questions.local.json"
    document = tmp_path / "document.md"
    template.write_text('[{"id": "case-1"}]', encoding="utf-8")
    document.write_text("example", encoding="utf-8")

    monkeypatch.setattr(bootstrap_evaluation, "get_engine", lambda: object())
    monkeypatch.setattr(
        bootstrap_evaluation,
        "get_embedding_provider",
        lambda: object(),
    )
    monkeypatch.setattr(bootstrap_evaluation, "sessionmaker", lambda **kwargs: object())
    monkeypatch.setattr(bootstrap_evaluation, "Session", lambda engine: FakeSessionContext())
    monkeypatch.setattr(
        bootstrap_evaluation,
        "get_or_create_user",
        lambda db, username: user,
    )
    monkeypatch.setattr(
        bootstrap_evaluation,
        "_get_or_create_knowledge_base",
        lambda db, user_id, name: knowledge_base,
    )
    monkeypatch.setattr(bootstrap_evaluation, "_ensure_index", lambda *args, **kwargs: None)

    result = bootstrap_evaluation.main(
        [
            "--dataset-template",
            str(template),
            "--dataset-output",
            str(output),
            "--documents",
            str(document),
        ]
    )

    assert result == 0
    assert "00000000-0000-4000-8000-000000000002" in output.read_text(
        encoding="utf-8"
    )
