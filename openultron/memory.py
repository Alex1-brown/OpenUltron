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
_FOLLOW_UP_CUES = (
    "продолж", "дальше", "а теперь", "а как", "а почему", "а что насчет",
    "а что насчёт", "тогда", "в этом случае", "это", "этот", "эта", "эти",
    "его", "ее", "её", "их", "там", "такой", "так", "тот же", "предыдущ",
    "как ты сказал", "ты говорил", "вернемся", "вернёмся",
    "continue", "go on", "what about", "and how", "why is that", "that one",
)


def _safe_text(value):
    """Normalize text so malformed Windows console surrogates cannot break SQLite."""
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
        self.db.commit()

    def remember(self, role, content):
        role = _safe_text(role)
        content = _safe_text(content)
        self.db.execute("INSERT INTO history(role, content, created_at) VALUES(?,?,?)",
                        (role, content, datetime.now(timezone.utc).isoformat()))
        self.db.commit()

    def add_note(self, content):
        content = _safe_text(content)
        self.db.execute("INSERT INTO notes(content, created_at) VALUES(?,?)",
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

    def get_relevant_history(self, message, limit=8):
        """Select context only for clear follow-ups or lexically related past turns.

        A standalone question does not inherit the previous topic merely because
        it was asked later. Follow-up cues preserve recent context; otherwise
        keyword overlap retrieves only matching exchanges.
        """
        limit = max(0, min(int(limit), 12))
        if not limit:
            return []
        recent = self.get_recent_history(limit=40, exclude_latest=True)
        if not recent:
            return []

        query = (message or "").strip().lower()
        if not query:
            return []
        # Match follow-up markers at the beginning only. A standalone question
        # such as "Что это за растение?" must not inherit the previous topic.
        is_follow_up = query.startswith((
            "продолж", "дальше", "а теперь", "а как", "а почему", "а что насчет",
            "а что насчёт", "тогда", "в этом случае", "это ", "этот ", "эта ",
            "эти ", "его ", "ее ", "её ", "их ", "там ", "такой ", "так ",
            "тот же", "предыдущ", "как ты сказал", "ты говорил", "вернемся",
            "вернёмся", "continue", "go on", "what about", "and how",
            "why is that", "that one",
        ))
        if is_follow_up:
            return recent[-limit:]

        query_terms = _keywords(query)
        if not query_terms:
            return []

        # Find user turns with meaningful overlap. Include the assistant reply
        # immediately following each matched user turn, not unrelated turns.
        selected = []
        for index, turn in enumerate(recent):
            if turn["role"] != "user":
                continue
            prior_terms = _keywords(turn["content"])
            if not prior_terms:
                continue
            overlap = len(query_terms & prior_terms)
            score = overlap / max(1, min(len(query_terms), len(prior_terms)))
            if score >= 0.34 or (overlap >= 2 and score >= 0.20):
                selected.append(index)
        if not selected:
            return []

        chosen = set()
        for index in selected[-max(1, limit // 2):]:
            chosen.add(index)
            if index + 1 < len(recent) and recent[index + 1]["role"] == "assistant":
                chosen.add(index + 1)
        return [turn for index, turn in enumerate(recent) if index in chosen][-limit:]

    def close(self):
        self.db.close()
