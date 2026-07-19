"""Create and restore-check PostgreSQL backups through Docker Compose.

The restore drill always targets a generated temporary database and removes it
after verification. It never restores over the configured application database.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKUP_DIR = PROJECT_ROOT / "backups"
SAFE_IDENTIFIER = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")


def _identifier(value: str, label: str) -> str:
    if not SAFE_IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a simple PostgreSQL identifier")
    return value


def _compose_command(*arguments: str) -> list[str]:
    return ["docker", "compose", "exec", "-T", "postgres", *arguments]


def _run(
    command: Sequence[str],
    *,
    stdin: BinaryIO | None = None,
    stdout: BinaryIO | int | None = None,
) -> subprocess.CompletedProcess[bytes]:
    result = subprocess.run(
        list(command),
        cwd=PROJECT_ROOT,
        stdin=stdin,
        stdout=stdout if stdout is not None else subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Command failed ({result.returncode}): {detail}")
    return result


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_backup(path: Path) -> int:
    """Validate the custom archive and return the number of listed entries."""
    with path.open("rb") as stream:
        result = _run(
            _compose_command("pg_restore", "--list"),
            stdin=stream,
        )
    lines = [line for line in result.stdout.splitlines() if line and not line.startswith(b";")]
    if not lines:
        raise RuntimeError("pg_restore accepted the archive but found no entries")
    return len(lines)


def create_backup(*, database: str, user: str, output: Path | None = None) -> Path:
    database = _identifier(database, "database")
    user = _identifier(user, "user")
    if output is None:
        timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        output = DEFAULT_BACKUP_DIR / f"{database}_{timestamp}.dump"
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output.open("wb") as stream:
            _run(
                _compose_command(
                    "pg_dump",
                    "--format=custom",
                    "--no-owner",
                    "--no-privileges",
                    "--username",
                    user,
                    "--dbname",
                    database,
                ),
                stdout=stream,
            )
        entry_count = validate_backup(output)
    except Exception:
        if output.exists():
            output.unlink()
        raise

    print(f"Backup: {output}")
    print(f"SHA256: {sha256_file(output)}")
    print(f"Archive entries: {entry_count}")
    return output


def restore_drill(path: Path, *, user: str) -> None:
    user = _identifier(user, "user")
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    entry_count = validate_backup(path)
    suffix = f"{datetime.now(UTC):%Y%m%d%H%M%S}_{os.getpid()}"
    temporary_database = _identifier(f"rag_restore_check_{suffix}", "temporary database")

    _run(_compose_command("createdb", "--username", user, temporary_database))
    try:
        with path.open("rb") as stream:
            _run(
                _compose_command(
                    "pg_restore",
                    "--exit-on-error",
                    "--no-owner",
                    "--no-privileges",
                    "--username",
                    user,
                    "--dbname",
                    temporary_database,
                ),
                stdin=stream,
            )
        result = _run(
            _compose_command(
                "psql",
                "--username",
                user,
                "--dbname",
                temporary_database,
                "--tuples-only",
                "--no-align",
                "--command",
                "SELECT COUNT(*) FROM alembic_version;",
            )
        )
        revision_rows = result.stdout.decode("utf-8", errors="replace").strip()
        if revision_rows != "1":
            raise RuntimeError(
                "Restored database does not contain exactly one Alembic revision row"
            )
    finally:
        _run(
            _compose_command(
                "dropdb",
                "--if-exists",
                "--force",
                "--username",
                user,
                temporary_database,
            )
        )

    print(f"Restore drill passed: {path}")
    print(f"Archive entries: {entry_count}")
    print(f"Temporary database removed: {temporary_database}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    backup_parser = subparsers.add_parser("backup", help="create and validate a backup")
    backup_parser.add_argument("--database", default="rag")
    backup_parser.add_argument("--user", default="rag")
    backup_parser.add_argument("--output", type=Path)

    drill_parser = subparsers.add_parser(
        "restore-drill",
        help="restore into a generated temporary database and remove it",
    )
    drill_parser.add_argument("backup", type=Path)
    drill_parser.add_argument("--user", default="rag")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    if arguments.command == "backup":
        create_backup(
            database=arguments.database,
            user=arguments.user,
            output=arguments.output,
        )
    else:
        restore_drill(arguments.backup, user=arguments.user)


if __name__ == "__main__":
    main()
