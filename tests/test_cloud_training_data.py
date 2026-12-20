import json
import tempfile
import unittest
from pathlib import Path

from openultron.cloud_training.train_lora import load_jsonl, normalize_record


class CloudTrainingDataTests(unittest.TestCase):
    def test_instruction_output_format(self):
        row = normalize_record(
            {"instruction": "Explain Python", "output": "Python is a language."}, 1
        )
        self.assertEqual(row[-2]["role"], "user")
        self.assertEqual(row[-1]["role"], "assistant")
        self.assertEqual(row[0]["role"], "system")

    def test_messages_format(self):
        row = normalize_record(
            {"messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]}, 1
        )
        self.assertEqual(row[-1]["content"], "Hello")

    def test_rejects_missing_assistant(self):
        with self.assertRaises(ValueError):
            normalize_record({"messages": [{"role": "user", "content": "Hi"}]}, 1)

    def test_loads_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text(
                json.dumps({"instruction": "Question", "output": "Answer"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(len(load_jsonl(path)), 1)


if __name__ == "__main__":
    unittest.main()
