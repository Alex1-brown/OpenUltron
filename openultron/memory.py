import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone

_STOP_WORDS = {
    "а", "и", "но", "или", "что", "это", "как", "где", "когда", "почему",
    "зачем", "мне", "моя", "мой", "мои", "ты", "вы", "он", "она", "они",
    "мы", "я", "в", "на", "по", "с", "к", "у", "за", "для", "из", "от",
    "the", "and", "or", "what", "how", "why", "where", "when", "is", "are",
    "to", "of", "in", "on", "for", "with", "it", "this", "that", "you",
}
_FOLLOW_UP_PREFIXES = (
    "продолж", "дальше", "а теперь", "а как", "а почему", "а что насчет",
    "а что насчёт", "тогда", "в этом случае", "это ", "этот ", "эта ",
    "эти ", "его ", "ее ", "её ", "их ", "там ", "такой ", "так ",
    "тот же", "предыдущ", "как ты сказал", "ты говорил", "вернемся",
    "вернёмся", "continue", "go on", "what about", "and how",
    "why is that", "that one",
)


def _safe_text(value):
    if not isinstance(value, str):
        value = str(value)
    return value.encode("utf-8", errors="replace").decode("utf-8")


def _keywords(text):
    words = re.findall(r"[a-zа-яё0-9_+-]{2,}", text.lower())
    return {word for word in words if word not in _STOP_WORDS}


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
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_meta (
            key TEXT PRIMARY KEY, value TEXT NOT NULL)""")
        self._fts_available = self._setup_fts()
        self.db.commit()

    def _setup_fts(self):
        try:
            self.db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS history_fts USING "
                "fts5(content, content='history', content_rowid='id', "
                "tokenize='unicode61 remove_diacritics 2')"
            )
            self.db.executescript("""
                CREATE TRIGGER IF NOT EXISTS history_ai AFTER INSERT ON history BEGIN
                    INSERT INTO history_fts(rowid, content) VALUES (new.id, new.content);
                END;
                CREATE TRIGGER IF NOT EXISTS history_ad AFTER DELETE ON history BEGIN
                    INSERT INTO history_fts(history_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                END;
                CREATE TRIGGER IF NOT EXISTS history_au AFTER UPDATE ON history BEGIN
                    INSERT INTO history_fts(history_fts, rowid, content)
                    VALUES ('delete', old.id, old.content);
                    INSERT INTO history_fts(rowid, content) VALUES (new.id, new.content);
                END;
            """)
            rebuilt = self.db.execute(
                "SELECT value FROM memory_meta WHERE key='fts_rebuilt_v1'"
            ).fetchone()
            if not rebuilt:
                self.db.execute("INSERT INTO history_fts(history_fts) VALUES ('rebuild')")
                self.db.execute(
                    "INSERT INTO memory_meta(key, value) VALUES ('fts_rebuilt_v1', '1')"
                )
            return True
        except sqlite3.OperationalError:
            return False

    def remember(self, role, content):
        self.db.execute("INSERT INTO history(role, content, created_at) VALUES(?,?,?)",
                        (_safe_text(role), _safe_text(content), datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def add_note(self, content):
        self.db.execute("INSERT INTO notes(content, created_at) VALUES(?,?)",
                        (_safe_text(content), datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def get_notes(self):
        rows = self.db.execute("SELECT content FROM notes ORDER BY id DESC LIMIT 50").fetchall()
        return [row[0] for row in rows]

    def get_recent_history(self, limit=8, exclude_latest=False):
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

    def _find_matching_user_turns(self, query_terms):
        latest = self.db.execute("SELECT MAX(id) FROM history").fetchone()[0]
        if latest is None:
            return []
        if self._fts_available:
            match = " OR ".join('"' + term.replace('"', '""') + '"' for term in sorted(query_terms))
            try:
                rows = self.db.execute(
                    "SELECT rowid FROM history_fts WHERE history_fts MATCH ? "
                    "ORDER BY bm25(history_fts) LIMIT 120", (match,)
                ).fetchall()
                ids = [row[0] for row in rows if row[0] != latest]
                if ids:
                    marks = ",".join("?" for _ in ids)
                    found = self.db.execute(
                        f"SELECT id, role, content FROM history WHERE id IN ({marks})", ids
                    ).fetchall()
                    return [row for row in found if row[1] == "user"]
            except sqlite3.OperationalError:
                pass
        rows = self.db.execute(
            "SELECT id, role, content FROM history WHERE id < ? ORDER BY id DESC LIMIT 3000",
            (latest,),
        ).fetchall()
        matches = []
        for row in rows:
            if row[1] != "user":
                continue
            terms = _keywords(row[2])
            overlap = len(query_terms & terms)
            score = overlap / max(1, min(len(query_terms), len(terms)))
            if score >= 0.34 or (overlap >= 2 and score >= 0.20):
                matches.append(row)
        return matches

    def get_relevant_history(self, message, limit=8):
        """FTS5 searches full local history; lexical retrieval is not semantic embedding search."""
        limit = max(0, min(int(limit), 12))
        query = (message or "").strip().lower()
        if not limit or not query:
            return []
        if query.startswith(_FOLLOW_UP_PREFIXES):
            return self.get_recent_history(limit=limit, exclude_latest=True)
        terms = _keywords(query)
        if not terms:
            return []
        matches = self._find_matching_user_turns(terms)
        if not matches:
            return []
        matches.sort(key=lambda row: row[0], reverse=True)
        selected_ids = []
        for user_id, _, _ in matches[:max(1, limit // 2)]:
            selected_ids.append(user_id)
            reply = self.db.execute(
                "SELECT id, role FROM history WHERE id > ? ORDER BY id LIMIT 1", (user_id,)
            ).fetchone()
            if reply and reply[1] == "assistant":
                selected_ids.append(reply[0])
        selected_ids = sorted(set(selected_ids))
        if not selected_ids:
            return []
        marks = ",".join("?" for _ in selected_ids)
        rows = self.db.execute(
            f"SELECT role, content FROM history WHERE id IN ({marks}) ORDER BY id",
            selected_ids,
        ).fetchall()
        return [{"role": role, "content": content} for role, content in rows][-limit:]

    def close(self):
        self.db.close()
