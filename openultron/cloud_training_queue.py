"""Local approval queue for optional cloud-training jobs.

This queue only records requests and prepares export manifests. It never uploads
chat history, calls a provider, starts a paid GPU, or submits training by itself.
"""
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class CloudTrainingQueue:
    def __init__(self, path=None):
        root = Path.home() / ".openultron"
        root.mkdir(parents=True, exist_ok=True)
        self.path = Path(path) if path else root / "cloud_training_queue.json"

    def _load(self):
        if not self.path.exists():
            return []
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("Training queue file must contain a JSON list.")
        return data

    def _save(self, items):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def create_request(self, goal, dataset_path, provider="kaggle", estimated_cost=None):
        goal = str(goal).strip()
        dataset = Path(dataset_path).expanduser().resolve()
        if not goal:
            raise ValueError("Training goal cannot be empty.")
        if not dataset.is_file():
            raise ValueError("Dataset file does not exist.")
        if provider not in {"kaggle", "colab", "runpod", "manual"}:
            raise ValueError("Unsupported provider. Choose kaggle, colab, runpod, or manual.")
        if estimated_cost is not None and float(estimated_cost) < 0:
            raise ValueError("Estimated cost cannot be negative.")
        item = {
            "id": uuid4().hex[:12],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "goal": goal,
            "dataset_path": str(dataset),
            "provider": provider,
            "estimated_cost": estimated_cost,
            "status": "pending_user_approval",
            "approved_at": None,
            "uploaded": False,
        }
        items = self._load()
        items.append(item)
        self._save(items)
        return item

    def list_requests(self):
        return self._load()

    def approve(self, request_id):
        items = self._load()
        for item in items:
            if item["id"] == request_id:
                if item["status"] != "pending_user_approval":
                    raise ValueError("Only pending requests can be approved.")
                item["status"] = "approved_for_manual_export"
                item["approved_at"] = datetime.now(timezone.utc).isoformat()
                self._save(items)
                return item
        raise ValueError("Training request was not found.")

    def export_manifest(self, request_id, destination):
        items = self._load()
        item = next((x for x in items if x["id"] == request_id), None)
        if item is None:
            raise ValueError("Training request was not found.")
        if item["status"] != "approved_for_manual_export":
            raise ValueError("User approval is required before exporting a cloud job manifest.")
        source = Path(item["dataset_path"])
        if not source.is_file():
            raise ValueError("Approved dataset is no longer available.")
        manifest = {
            "warning": "Manual export only. Review dataset contents and remove personal data/secrets before upload.",
            "request": item,
            "dataset_filename": source.name,
            "dataset_size_bytes": source.stat().st_size,
            "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
            "training_entrypoint": "openultron/cloud_training/train_lora.py",
            "requires_separate_holdout": True,
        }
        target = Path(destination).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(target)
