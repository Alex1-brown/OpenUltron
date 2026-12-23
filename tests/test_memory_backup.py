import sqlite3
import tempfile
import unittest
from pathlib import Path

from openultron.memory_backup import BackupError, backup_database, restore_database


class MemoryBackupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.database = self.root / "memory.sqlite3"
        self.backup = self.root / "memory.bak"
        self._create_db(self.database, "original")

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _create_db(path, note):
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE history (id INTEGER PRIMARY KEY, role TEXT, content TEXT, created_at TEXT)")
            db.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, content TEXT, created_at TEXT)")
            db.execute("INSERT INTO notes(content, created_at) VALUES (?, 'now')", (note,))

    def test_backup_contains_consistent_memory_data(self):
        backup_database(self.database, self.backup)
        with sqlite3.connect(self.backup) as db:
            self.assertEqual(db.execute("SELECT content FROM notes").fetchone()[0], "original")

    def test_restore_preserves_current_database_first(self):
        backup_database(self.database, self.backup)
        with sqlite3.connect(self.database) as db:
            db.execute("UPDATE notes SET content='newer'")
        restore_database(self.backup, self.database)
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT content FROM notes").fetchone()[0], "original")
        self.assertEqual(len(list(self.root.glob("memory.sqlite3.before-restore-*.bak"))), 1)

    def test_rejects_invalid_backup_without_changing_database(self):
        self.backup.write_text("not a database", encoding="utf-8")
        with self.assertRaises(BackupError):
            restore_database(self.backup, self.database)
        with sqlite3.connect(self.database) as db:
            self.assertEqual(db.execute("SELECT content FROM notes").fetchone()[0], "original")

    def test_rejects_same_source_and_destination(self):
        with self.assertRaises(BackupError):
            backup_database(self.database, self.database)


if __name__ == "__main__":
    unittest.main()
