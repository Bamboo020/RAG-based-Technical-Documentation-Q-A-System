from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import database_backup


def test_identifier_rejects_shell_or_sql_syntax() -> None:
    with pytest.raises(ValueError):
        database_backup._identifier("rag;drop database rag", "database")


def test_create_backup_writes_validated_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "backup.dump"
    calls: list[list[str]] = []

    def fake_run(command, *, stdin=None, stdout=None):
        calls.append(list(command))
        if stdout is not None:
            stdout.write(b"custom archive")
            return subprocess.CompletedProcess(command, 0, b"", b"")
        return subprocess.CompletedProcess(command, 0, b"; header\nentry one\n", b"")

    monkeypatch.setattr(database_backup, "_run", fake_run)

    created = database_backup.create_backup(database="rag", user="rag", output=output)

    assert created == output.resolve()
    assert output.read_bytes() == b"custom archive"
    assert any("pg_dump" in command for command in calls)
    assert any("pg_restore" in command and "--list" in command for command in calls)


def test_restore_drill_uses_and_removes_generated_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backup = tmp_path / "backup.dump"
    backup.write_bytes(b"custom archive")
    commands: list[list[str]] = []

    monkeypatch.setattr(database_backup, "validate_backup", lambda path: 12)

    def fake_run(command, *, stdin=None, stdout=None):
        commands.append(list(command))
        output = b"1\n" if "psql" in command else b""
        return subprocess.CompletedProcess(command, 0, output, b"")

    monkeypatch.setattr(database_backup, "_run", fake_run)

    database_backup.restore_drill(backup, user="rag")

    createdb = next(command for command in commands if "createdb" in command)
    dropdb = next(command for command in commands if "dropdb" in command)
    temporary_database = createdb[-1]
    assert temporary_database.startswith("rag_restore_check_")
    assert dropdb[-1] == temporary_database
    assert "--force" in dropdb
