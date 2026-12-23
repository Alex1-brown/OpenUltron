import json
import tempfile
import unittest
from pathlib import Path

from openultron.model_updates import validate_adapter, install_adapter, rollback_adapter
from openultron.cloud_training_queue import CloudTrainingQueue


class ModelUpdateTests(unittest.TestCase):
    def test_validates_matching_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "candidate"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "peft_type": "LORA"
            }), encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"test")
            self.assertEqual(validate_adapter(adapter)["peft_type"], "LORA")

    def test_rejects_adapter_for_wrong_base_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "candidate"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": "different/model",
                "peft_type": "LORA"
            }), encoding="utf-8")
            (adapter / "adapter_model.bin").write_bytes(b"test")
            with self.assertRaises(ValueError):
                validate_adapter(adapter)

    def test_install_and_rollback_preserve_base_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "models/base").mkdir(parents=True)
            (root / "models/base/config.json").write_text("{}", encoding="utf-8")
            active = root / "models/adapter"
            active.mkdir()
            (active / "old.txt").write_text("old", encoding="utf-8")
            candidate = root / "candidate"
            candidate.mkdir()
            (candidate / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "peft_type": "LORA"
            }), encoding="utf-8")
            (candidate / "adapter_model.safetensors").write_bytes(b"new")
            install_adapter(candidate, root=root)
            self.assertTrue((active / "adapter_model.safetensors").is_file())
            rollback_adapter(root=root)
            self.assertEqual((active / "old.txt").read_text(encoding="utf-8"), "old")
            self.assertTrue((root / "models/base/config.json").is_file())

    def test_cloud_request_requires_explicit_approval_before_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset = root / "data.jsonl"
            dataset.write_text('{"instruction":"test","output":"answer"}\n', encoding="utf-8")
            queue = CloudTrainingQueue(root / "queue.json")
            item = queue.create_request("Improve Python explanations", dataset, provider="kaggle")
            with self.assertRaises(ValueError):
                queue.export_manifest(item["id"], root / "manifest.json")
            queue.approve(item["id"])
            manifest = queue.export_manifest(item["id"], root / "manifest.json")
            self.assertTrue(Path(manifest).is_file())


if __name__ == "__main__":
    unittest.main()
