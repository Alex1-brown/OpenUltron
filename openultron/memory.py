import sqlite3
from pathlib import Path
from datetime import datetime, timezone


def _safe_text(value):
    """Normalize text so malformed Windows console surrogates cannot break SQLite."""
    if not isinstance(value, str):
        value = str(value)
    return value.encode("utf-8", errors="replace").decode("utf-8")


class Memory:
    def __init__(self, path=None):
        data_dir = Path.home() / ".openultron"
        data_dir.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path or data_dir / "memory.sqlite3"))
        self.db.execute("""CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY, role TEXT NOT NULL, content TEXT NOT NULL,
            created_at TEXT NOT NULL)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY, content TEXT NOT NULL, created_at TEXT NOT NULL)""")
        self.db.commit()

    def remember(self, role, content):
        role = _safe_text(role)
        content = _safe_text(content)
        self.db.execute("INSERT INTO history(role, content, created_at) VALUES(?,?,?)",
                        (role, content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def add_note(self, content):
        content = _safe_text(content)
        self.db.execute("INSERT INTO notes(content, created_at) VALUES(?,?,?)",
                        (content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def get_notes(self):
        rows = self.db.execute("SELECT content FROM notes ORDER BY id DESC LIMIT 50").fetchall()
        return [row[0] for row in rows]

    def get_recent_history(self, limit=8, exclude_latest=False):
        """Return recent conversation turns in chronological order."""
        limit = max(0, min(int(limit), 50))
        if not limit:
            return []
        rows = self.db.execute(
            "SELECT role, content FROM history ORDER BY id DESC LIMIT ?",
            (limit + (1 if exclude_latest else 0),),
        ).fetchall()
        rows.reverse()
        if exclude_latest and rows:
            rows = rows[:-1]
        return [{"role": role, "content": content} for role, content in rows]

    def close(self):
        self.db.close()
