"""Validate the checked-in RAG evaluation question dataset."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any
from uuid import UUID


DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[1] / "eval_data" / "questions.json"
)
REQUIRED_CASE_FIELDS = {
    "id",
    "knowledge_base_id",
    "question",
    "expected_sources",
    "reference_answer",
    "tags",
}
SOURCE_FIELDS = {"document_name", "page_number", "heading", "keywords"}
REQUIRED_TAGS = {
    "single_document_fact",
    "cross_paragraph",
    "keyword",
    "semantic_paraphrase",
    "unanswerable",
}
MINIMUM_CASES = 20


class DatasetValidationError(ValueError):
    """Report all validation failures found in an evaluation dataset."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def _is_non_empty_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_string_list(value: object, path: str, errors: list[str]) -> None:
    if not isinstance(value, list) or not value:
        errors.append(f"{path} must be a non-empty array")
        return

    if any(not _is_non_empty_string(item) for item in value):
        errors.append(f"{path} must contain only non-empty strings")
    elif len(value) != len(set(value)):
        errors.append(f"{path} must not contain duplicates")


def _validate_source(source: object, path: str, errors: list[str]) -> None:
    if not isinstance(source, dict):
        errors.append(f"{path} must be an object")
        return

    unknown_fields = set(source) - SOURCE_FIELDS
    if unknown_fields:
        errors.append(f"{path} has unknown fields: {sorted(unknown_fields)}")

    if not _is_non_empty_string(source.get("document_name")):
        errors.append(f"{path}.document_name must be a non-empty string")

    if "page_number" in source:
        page_number = source["page_number"]
        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            errors.append(f"{path}.page_number must be a positive integer")

    if "heading" in source and not _is_non_empty_string(source["heading"]):
        errors.append(f"{path}.heading must be a non-empty string when present")

    if "keywords" in source:
        _validate_string_list(source["keywords"], f"{path}.keywords", errors)


def validate_dataset(data: object) -> list[dict[str, Any]]:
    """Return validated cases or raise ``DatasetValidationError``."""

    errors: list[str] = []
    if not isinstance(data, list):
        raise DatasetValidationError(["dataset root must be an array"])

    if len(data) < MINIMUM_CASES:
        errors.append(f"dataset must contain at least {MINIMUM_CASES} cases")

    seen_ids: set[str] = set()
    covered_tags: set[str] = set()

    for index, case in enumerate(data):
        path = f"cases[{index}]"
        if not isinstance(case, dict):
            errors.append(f"{path} must be an object")
            continue

        missing_fields = REQUIRED_CASE_FIELDS - set(case)
        unknown_fields = set(case) - REQUIRED_CASE_FIELDS
        if missing_fields:
            errors.append(f"{path} is missing fields: {sorted(missing_fields)}")
        if unknown_fields:
            errors.append(f"{path} has unknown fields: {sorted(unknown_fields)}")

        case_id = case.get("id")
        if not _is_non_empty_string(case_id):
            errors.append(f"{path}.id must be a non-empty string")
        elif case_id in seen_ids:
            errors.append(f"{path}.id duplicates {case_id!r}")
        else:
            seen_ids.add(case_id)

        knowledge_base_id = case.get("knowledge_base_id")
        if not _is_non_empty_string(knowledge_base_id):
            errors.append(f"{path}.knowledge_base_id must be a UUID string")
        else:
            try:
                UUID(knowledge_base_id)
            except ValueError:
                errors.append(f"{path}.knowledge_base_id must be a UUID string")

        for field in ("question", "reference_answer"):
            if not _is_non_empty_string(case.get(field)):
                errors.append(f"{path}.{field} must be a non-empty string")

        expected_sources = case.get("expected_sources")
        if not isinstance(expected_sources, list):
            errors.append(f"{path}.expected_sources must be an array")
        else:
            for source_index, source in enumerate(expected_sources):
                _validate_source(
                    source,
                    f"{path}.expected_sources[{source_index}]",
                    errors,
                )

        tags = case.get("tags")
        _validate_string_list(tags, f"{path}.tags", errors)
        if isinstance(tags, list):
            valid_tags = {tag for tag in tags if _is_non_empty_string(tag)}
            covered_tags.update(valid_tags)
            is_unanswerable = "unanswerable" in valid_tags
            if isinstance(expected_sources, list):
                if is_unanswerable and expected_sources:
                    errors.append(
                        f"{path}.expected_sources must be empty for unanswerable cases"
                    )
                elif not is_unanswerable and not expected_sources:
                    errors.append(
                        f"{path}.expected_sources must not be empty for answerable cases"
                    )

    missing_tags = REQUIRED_TAGS - covered_tags
    if missing_tags:
        errors.append(f"dataset is missing required tags: {sorted(missing_tags)}")

    if errors:
        raise DatasetValidationError(errors)
    return data


def load_and_validate_dataset(path: Path | str = DEFAULT_DATASET_PATH) -> list[dict[str, Any]]:
    """Load UTF-8 JSON from ``path`` and validate its complete structure."""

    dataset_path = Path(path)
    try:
        with dataset_path.open(encoding="utf-8") as dataset_file:
            data = json.load(dataset_file)
    except FileNotFoundError as exc:
        raise DatasetValidationError([f"dataset file not found: {dataset_path}"]) from exc
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            [f"invalid JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"]
        ) from exc

    return validate_dataset(data)


def main(argv: list[str] | None = None) -> int:
    """Run validation as a command-line utility."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="evaluation dataset JSON path",
    )
    args = parser.parse_args(argv)

    try:
        cases = load_and_validate_dataset(args.path)
    except DatasetValidationError as exc:
        for error in exc.errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(f"Validated {len(cases)} evaluation cases from {args.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
