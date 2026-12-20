import tempfile
import unittest
from pathlib import Path

from openultron.local_llm import LocalLLM


class LocalLLMTests(unittest.TestCase):
    def test_missing_model_files_are_not_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm = LocalLLM(root / "base", root / "adapter")
            self.assertFalse(llm.is_configured)

    def test_base_model_is_enough_without_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "base"
            base.mkdir()
            (base / "config.json").write_text("{}", encoding="utf-8")
            llm = LocalLLM(base, root / "adapter")
            self.assertTrue(llm.is_configured)

    def test_generate_refuses_to_download_or_guess_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            llm = LocalLLM(root / "base", root / "adapter")
            with self.assertRaisesRegex(FileNotFoundError, "models/base"):
                llm.generate("Привет")


if __name__ == "__main__":
    unittest.main()
