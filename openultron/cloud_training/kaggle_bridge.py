"""Prepare and operate the free Kaggle LoRA workflow through the Kaggle CLI.

This tool never uploads data or starts a remote job without an explicit command.
It never reads, stores, or prints Kaggle API credentials.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/Alex1-brown/OpenUltron.git"
NOTEBOOK_NAME = "OpenUltron_Kaggle_LoRA.ipynb"


def _slug(value):
    value = value.strip().lower().replace("_", "-").replace(" ", "-")
    if not value or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in value):
        raise ValueError("Kaggle slugs may contain only lowercase letters, numbers, and hyphens")
    return value


def prepare(data, eval_data, username, dataset_slug, kernel_slug, output_dir):
    data, eval_data = Path(data), Path(eval_data)
    if not data.is_file() or not eval_data.is_file():
        raise FileNotFoundError("Both training and holdout JSONL files must exist")
    if data.resolve() == eval_data.resolve():
        raise ValueError("Training and holdout files must be separate")
    username, dataset_slug, kernel_slug = _slug(username), _slug(dataset_slug), _slug(kernel_slug)
    target = Path(output_dir).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {target}")
    target.mkdir(parents=True, exist_ok=True)

    dataset_dir = target / "dataset"
    dataset_dir.mkdir()
    shutil.copy2(data, dataset_dir / "openultron_seed_train.jsonl")
    shutil.copy2(eval_data, dataset_dir / "openultron_seed_eval.jsonl")
    (dataset_dir / "dataset-metadata.json").write_text(json.dumps({
        "title": "OpenUltron private LoRA training data",
        "id": f"{username}/{dataset_slug}",
        "licenses": [{"name": "CC0-1.0"}]
    }, indent=2), encoding="utf-8")

    kernel_dir = target / "kernel"
    kernel_dir.mkdir()
    notebook_source = Path(__file__).resolve().parents[2] / "cloud_training" / NOTEBOOK_NAME
    if not notebook_source.is_file():
        raise FileNotFoundError(f"Notebook template missing: {notebook_source}")
    shutil.copy2(notebook_source, kernel_dir / NOTEBOOK_NAME)
    (kernel_dir / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{kernel_slug}",
        "title": "OpenUltron free LoRA training",
        "code_file": NOTEBOOK_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [f"{username}/{dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": []
    }, indent=2), encoding="utf-8")
    return {"dataset_dir": str(dataset_dir), "kernel_dir": str(kernel_dir),
            "dataset_id": f"{username}/{dataset_slug}",
            "kernel_id": f"{username}/{kernel_slug}"}


def run_kaggle(args):
    command = ["kaggle", *args]
    print("Running:", " ".join(command))
    return subprocess.run(command, check=True)


def main():
    parser = argparse.ArgumentParser(description="Explicitly control OpenUltron's free Kaggle training workflow")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="Create private dataset and GPU notebook upload folders; does not upload")
    p.add_argument("--data", required=True)
    p.add_argument("--eval-data", required=True)
    p.add_argument("--username", required=True, help="Your Kaggle username")
    p.add_argument("--dataset-slug", default="openultron-training-data")
    p.add_argument("--kernel-slug", default="openultron-free-lora")
    p.add_argument("--output-dir", default="kaggle-openultron-job")

    p = sub.add_parser("upload-data", help="Upload the prepared dataset as private (explicit network action)")
    p.add_argument("--prepared-dir", default="kaggle-openultron-job")

    p = sub.add_parser("launch", help="Push the GPU notebook to Kaggle (explicit remote execution request)")
    p.add_argument("--prepared-dir", default="kaggle-openultron-job")

    p = sub.add_parser("status", help="Check a Kaggle kernel status")
    p.add_argument("--kernel", required=True, help="username/kernel-slug")

    p = sub.add_parser("download", help="Download the completed notebook output")
    p.add_argument("--kernel", required=True, help="username/kernel-slug")
    p.add_argument("--output-dir", default="openultron-kaggle-output")

    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.data, args.eval_data, args.username, args.dataset_slug,
                         args.kernel_slug, args.output_dir)
        print(json.dumps(result, indent=2))
        print("Next: inspect the files, then explicitly run upload-data and launch.")
    elif args.command == "upload-data":
        dataset_dir = Path(args.prepared_dir) / "dataset"
        if not (dataset_dir / "dataset-metadata.json").is_file():
            raise SystemExit("Prepared dataset not found. Run prepare first.")
        run_kaggle(["datasets", "create", "-p", str(dataset_dir), "--dir-mode", "zip"])
    elif args.command == "launch":
        kernel_dir = Path(args.prepared_dir) / "kernel"
        if not (kernel_dir / "kernel-metadata.json").is_file():
            raise SystemExit("Prepared kernel not found. Run prepare first.")
        print("This requests a GPU notebook run on Kaggle. Free GPU availability is not guaranteed.")
        run_kaggle(["kernels", "push", "-p", str(kernel_dir)])
    elif args.command == "status":
        run_kaggle(["kernels", "status", args.kernel])
    elif args.command == "download":
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        run_kaggle(["kernels", "output", args.kernel, "-p", args.output_dir])


if __name__ == "__main__":
    main()
