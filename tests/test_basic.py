import unittest
from openultron.brain import safe_calculate
from openultron.neural import TinyIntentModel
from openultron.skills import SkillManager


class OpenUltronTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(safe_calculate("2 + 3 * 4"), 14)

    def test_rejects_python_calls(self):
        with self.assertRaises(Exception):
            safe_calculate("__import__('os').system('whoami')")

    def test_intent_model(self):
        model = TinyIntentModel()
        model.train_defaults()
        self.assertEqual(model.predict("привет"), "greeting")

    def test_skill_guard(self):
        self.assertIn("ОТКЛОНЕНО", SkillManager.check_source("import os"))


if __name__ == "__main__":
    unittest.main()
