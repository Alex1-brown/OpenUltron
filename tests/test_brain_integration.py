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

    def test_memory_does_not_leak_unrelated_previous_topic(self):
        self.memory.remember("user", "Давай продолжим проект OpenUltron")
        self.memory.remember("assistant", "Мы обсуждали локальную модель и память.")
        self.memory.remember("user", "Что такое фотосинтез?")
        context = self.memory.get_relevant_history("Что такое фотосинтез?", limit=8)
        self.assertEqual(context, [])

    def test_memory_retrieves_relevant_topic_after_restart(self):
        self.memory.remember("user", "Продолжаем проект OpenUltron и локальную модель")
        self.memory.remember("assistant", "Обсуждали Qwen и локальную память.")
        self.memory.remember("user", "Вернёмся к OpenUltron и модели")
        context = self.memory.get_relevant_history("Вернёмся к OpenUltron и модели", limit=8)
        self.assertEqual(len(context), 2)
        self.assertEqual(context[0]["role"], "user")

    def test_short_follow_up_keeps_recent_context(self):
        self.memory.remember("user", "Как устроена память OpenUltron?")
        self.memory.remember("assistant", "Она хранит историю в SQLite.")
        self.memory.remember("user", "А как это работает?")
        context = self.memory.get_relevant_history("А как это работает?", limit=8)
        self.assertEqual(len(context), 2)

    def test_builtin_command_still_works_without_local_model(self):
        with patch("openultron.brain.TinyIntentModel", UnknownIntentModel), patch(
            "openultron.brain.LocalLLM", MissingLocalLLM
        ):
            brain = OpenUltronBrain(self.memory)
            answer = brain.respond("заметка: проверить интеграцию")

        self.assertEqual(answer, "Заметка сохранена локально.")
        self.assertEqual(self.memory.get_notes(), ["проверить интеграцию"])


    def test_memory_retrieves_topic_older_than_recent_window(self):
        self.memory.remember("user", "Обсудим алгоритм бинарного поиска")
        self.memory.remember("assistant", "Бинарный поиск работает на отсортированном массиве за O(log n).")
        for index in range(45):
            self.memory.remember("user", f"Независимая тема номер {index} о погоде")
            self.memory.remember("assistant", f"Ответ о погоде номер {index}.")
        self.memory.remember("user", "Вернись к алгоритму бинарного поиска")
        context = self.memory.get_relevant_history("Объясни алгоритм бинарного поиска", limit=8)
        self.assertTrue(any("бинарного поиска" in turn["content"].lower() for turn in context))
        self.assertTrue(any("отсортированном массиве" in turn["content"].lower() for turn in context))

    def test_memory_does_not_attach_unrelated_recent_topic_to_new_question(self):
        self.memory.remember("user", "Продолжаем OpenUltron и LoRA обучение")
        self.memory.remember("assistant", "Обсуждали адаптер и облачный GPU.")
        self.memory.remember("user", "Новый вопрос: как устроен фотосинтез?")
        context = self.memory.get_relevant_history("Как устроен фотосинтез?", limit=8)
        self.assertEqual(context, [])

    def test_memory_fts_index_tracks_new_turns(self):
        self.memory.remember("user", "Разберём Python декораторы")
        self.memory.remember("assistant", "Декоратор оборачивает функцию и расширяет её поведение.")
        context = self.memory.get_relevant_history("Объясни Python декораторы", limit=8)
        self.assertTrue(context)
        self.assertIn("Декоратор", context[-1]["content"])


if __name__ == "__main__":
    unittest.main()
