import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from openultron.brain import OpenUltronBrain
from openultron.memory import Memory


class UnknownIntentModel:
    def train_defaults(self):
        pass

    def predict(self, message):
        return "unknown"


class MissingLocalLLM:
    @property
    def is_configured(self):
        return False

    def generate(self, message, history=None):
        raise FileNotFoundError("model files are absent")


class BrainIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.memory = Memory(Path(self.temp_dir.name) / "memory.sqlite3")

    def tearDown(self):
        self.memory.close()
        self.temp_dir.cleanup()

    def test_unknown_question_falls_back_cleanly_without_model(self):
        with patch("openultron.brain.TinyIntentModel", UnknownIntentModel), patch(
            "openultron.brain.LocalLLM", MissingLocalLLM
        ):
            brain = OpenUltronBrain(self.memory)
            answer = brain.respond("Объясни, что такое гравитация")

        self.assertIn("языковая модель ещё не установлена", answer)
        rows = self.memory.db.execute(
            "SELECT role, content FROM history ORDER BY id"
        ).fetchall()
        self.assertEqual(rows[0], ("user", "Объясни, что такое гравитация"))
        self.assertEqual(rows[1], ("assistant", answer))

    def test_status_reports_offline_model_configuration(self):
        with patch("openultron.brain.TinyIntentModel", UnknownIntentModel), patch(
            "openultron.brain.LocalLLM", MissingLocalLLM
        ):
            brain = OpenUltronBrain(self.memory)
            answer = brain.respond("статус")
        self.assertIn("файлы локальной LLM не найдены", answer)
        self.assertIn("Облачные API: не используются", answer)

    def test_memory_returns_recent_turns_in_order_and_excludes_current(self):
        self.memory.remember("user", "first")
        self.memory.remember("assistant", "second")
        self.memory.remember("user", "current")
        self.assertEqual(
            self.memory.get_recent_history(limit=8, exclude_latest=True),
            [
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": "second"},
            ],
        )

    def test_builtin_command_still_works_without_local_model(self):
        with patch("openultron.brain.TinyIntentModel", UnknownIntentModel), patch(
            "openultron.brain.LocalLLM", MissingLocalLLM
        ):
            brain = OpenUltronBrain(self.memory)
            answer = brain.respond("заметка: проверить интеграцию")

        self.assertEqual(answer, "Заметка сохранена локально.")
        self.assertEqual(self.memory.get_notes(), ["проверить интеграцию"])


if __name__ == "__main__":
    unittest.main()
