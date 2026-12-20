import tempfile
import unittest
from pathlib import Path
from openultron.brain import safe_calculate
from openultron.neural import TinyIntentModel
from openultron.skills import SkillManager


class OpenUltronTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(safe_calculate("2 + 3 * 4"), 14)

    def test_calculator_rejects_oversized_expression(self):
        with self.assertRaises(ValueError):
            safe_calculate("9" * 201)

    def test_calculator_rejects_extreme_power(self):
        with self.assertRaises(ValueError):
            safe_calculate("1000001 ** 8")

    def test_rejects_python_calls(self):
        with self.assertRaises(Exception):
            safe_calculate("__import__('os').system('whoami')")

    def test_model_learning_persists(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.json"
            model = TinyIntentModel(path)
            model.train_defaults()
            model.learn_example("добрый вечер", "greeting")
            restored = TinyIntentModel(path)
            self.assertEqual(restored.predict("добрый вечер"), "greeting")

    def test_unknown_label_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            model = TinyIntentModel(Path(folder) / "weights.json")
            with self.assertRaises(ValueError):
                model.learn_example("пример", "unknown_label")

    def test_skill_guard(self):
        self.assertIn("ОТКЛОНЕНО", SkillManager.check_source("import os"))
        self.assertIn("ОТКЛОНЕНО", SkillManager.check_source("import builtins"))
        self.assertIn("ОТКЛОНЕНО", SkillManager.check_source("builtins.open('x')"))


if __name__ == "__main__":
    unittest.main()
