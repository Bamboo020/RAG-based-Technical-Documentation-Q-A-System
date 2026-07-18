"""Tests for the checked-in evaluation dataset and its validator."""

from __future__ import annotations

from copy import deepcopy

import pytest

from scripts.validate_eval_data import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    REQUIRED_TAGS,
    load_and_validate_dataset,
    main,
    validate_dataset,
)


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
