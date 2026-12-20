import sqlite3
from pathlib import Path
from datetime import datetime, timezone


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
        self.db.execute("INSERT INTO history(role, content, created_at) VALUES(?,?,?)",
                        (role, content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def add_note(self, content):
        self.db.execute("INSERT INTO notes(content, created_at) VALUES(?,?)",
                        (content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def get_notes(self):
        rows = self.db.execute("SELECT content FROM notes ORDER BY id DESC LIMIT 50").fetchall()
        return [row[0] for row in rows]

    def close(self):
        self.db.close()
