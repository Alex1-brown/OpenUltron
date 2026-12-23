"""Create and restore consistent backups of OpenUltron's SQLite memory."""

from __future__ import annotations

import argparse
import os
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path


class BackupError(RuntimeError):
    """Raised when a memory backup is missing, invalid, or unsafe to restore."""


def _validate_database(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise BackupError(f"Database file is missing or empty: {path}")
    try:
        with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
            integrity = db.execute("PRAGMA integrity_check").fetchone()
            if not integrity or integrity[0] != "ok":
                raise BackupError(f"SQLite integrity check failed: {integrity}")
            tables = {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not {"history", "notes"}.issubset(tables):
                raise BackupError("The file is not an OpenUltron memory database.")
    except sqlite3.DatabaseError as exc:
        raise BackupError(f"Cannot read SQLite database: {exc}") from exc


def _copy_database(source: Path, destination: Path) -> None:
    source_db = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True)
    destination_db = sqlite3.connect(str(destination))
    try:
        source_db.backup(destination_db)
        destination_db.commit()
    finally:
        destination_db.close()
        source_db.close()


def backup_database(source, destination) -> Path:
    """Create a consistent SQLite snapshot without copying a live DB file directly."""
    source = Path(source).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if source == destination:
        raise BackupError("Backup destination must differ from the active database.")
    _validate_database(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        _copy_database(source, temporary)
        _validate_database(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def restore_database(backup, destination) -> Path:
    """Restore a validated backup, preserving the current DB before replacement."""
    backup = Path(backup).expanduser().resolve()
    destination = Path(destination).expanduser().resolve()
    if backup == destination:
        raise BackupError("Backup and active database paths must differ.")
    _validate_database(backup)
    destination.parent.mkdir(parents=True, exist_ok=True)

    safety_copy = None
    if destination.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safety_copy = destination.with_name(
            f"{destination.name}.before-restore-{stamp}.bak"
        )
        backup_database(destination, safety_copy)

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".restore", dir=destination.parent
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        _copy_database(backup, temporary)
        _validate_database(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="OpenUltron SQLite memory backup tool")
    subparsers = parser.add_subparsers(dest="command", required=True)
    backup_parser = subparsers.add_parser("backup", help="create a consistent backup")
    backup_parser.add_argument("--db", default=str(Path.home() / ".openultron" / "memory.sqlite3"))
    backup_parser.add_argument("--output", default=None)
    restore_parser = subparsers.add_parser("restore", help="restore a backup")
    restore_parser.add_argument("backup")
    restore_parser.add_argument("--db", default=str(Path.home() / ".openultron" / "memory.sqlite3"))
    args = parser.parse_args(argv)

    try:
        if args.command == "backup":
            output = args.output or (
                str(Path(args.db).expanduser())
                + "." + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + ".bak"
            )
            result = backup_database(args.db, output)
        else:
            result = restore_database(args.backup, args.db)
        print(f"Memory database saved: {result}")
        return 0
    except (BackupError, OSError) as exc:
        parser.exit(1, f"Error: {exc}\\n")


if __name__ == "__main__":
    raise SystemExit(main())
