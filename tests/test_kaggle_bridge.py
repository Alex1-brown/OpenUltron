import json
import tempfile
import unittest
from pathlib import Path

from openultron.cloud_training.kaggle_bridge import prepare


class KaggleBridgeTests(unittest.TestCase):
    def test_prepare_creates_private_dataset_and_gpu_kernel(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            holdout = root / "eval.jsonl"
            train.write_text('{"instruction":"a","output":"b"}\n', encoding="utf-8")
            holdout.write_text('{"instruction":"c","output":"d"}\n', encoding="utf-8")
            result = prepare(train, holdout, "test_user", "private-data", "trial-run", root / "job")
            dataset_meta = json.loads((Path(result["dataset_dir"]) / "dataset-metadata.json").read_text())
            kernel_meta = json.loads((Path(result["kernel_dir"]) / "kernel-metadata.json").read_text())
            self.assertEqual(dataset_meta["id"], "test-user/private-data")
            self.assertEqual(kernel_meta["dataset_sources"], ["test-user/private-data"])
            self.assertTrue(kernel_meta["is_private"])
            self.assertTrue(kernel_meta["enable_gpu"])
            self.assertTrue((Path(result["dataset_dir"]) / "openultron_seed_train.jsonl").is_file())
            self.assertTrue((Path(result["dataset_dir"]) / "openultron_seed_eval.jsonl").is_file())

    def test_rejects_same_train_and_eval_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "same.jsonl"
            path.write_text('{"instruction":"a","output":"b"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare(path, path, "test", "data", "kernel", Path(tmp) / "job")

    def test_refuses_overwrite_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, holdout = root / "train.jsonl", root / "eval.jsonl"
            train.write_text("x", encoding="utf-8")
            holdout.write_text("y", encoding="utf-8")
            out = root / "job"
            out.mkdir()
            (out / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare(train, holdout, "test", "data", "kernel", out)


if __name__ == "__main__":
    unittest.main()
