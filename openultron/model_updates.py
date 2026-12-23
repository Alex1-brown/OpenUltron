"""Safe local lifecycle management for downloaded LoRA adapters.

This module does not contact cloud providers and never downloads files. A user
must manually obtain an adapter from an approved training run, evaluate it,
and explicitly install it. The base model remains untouched.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

EXPECTED_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def project_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def model_paths(root=None):
    root = Path(root) if root else project_root()
    models = root / "models"
    return {
        "base": models / "base",
        "active": models / "adapter",
        "backup": models / "adapter.previous",
        "models": models,
    }


def validate_adapter(source, expected_base=EXPECTED_BASE_MODEL):
    source = Path(source).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Adapter folder does not exist: {source}")
    config_path = source / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError("Missing adapter_config.json; this is not a PEFT LoRA adapter.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    weight_files = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((source / name).is_file() for name in weight_files):
        raise ValueError("Missing adapter weights (adapter_model.safetensors or adapter_model.bin).")
    declared_base = config.get("base_model_name_or_path")
    if declared_base and expected_base and declared_base.rstrip("/") != expected_base.rstrip("/"):
        raise ValueError(
            f"Adapter expects base model {declared_base!r}, not {expected_base!r}."
        )
    if config.get("peft_type") not in (None, "LORA"):
        raise ValueError(f"Unsupported PEFT type: {config.get('peft_type')!r}.")
    return {
        "source": str(source),
        "base_model": declared_base or expected_base,
        "peft_type": config.get("peft_type", "LORA"),
        "weights": [name for name in weight_files if (source / name).is_file()],
    }


def install_adapter(source, root=None, expected_base=EXPECTED_BASE_MODEL):
    paths = model_paths(root)
    if not (paths["base"] / "config.json").is_file():
        raise ValueError("Base model is missing in models/base. Adapter alone cannot run.")
    info = validate_adapter(source, expected_base=expected_base)
    paths["models"].mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="openultron-adapter-", dir=paths["models"]))
    staged = temp_dir / "adapter"
    try:
        shutil.copytree(Path(info["source"]), staged)
        # Preserve the previous working adapter before swapping the active one.
        if paths["backup"].exists():
            shutil.rmtree(paths["backup"])
        if paths["active"].exists():
            os.replace(paths["active"], paths["backup"])
        try:
            os.replace(staged, paths["active"])
        except Exception:
            if paths["backup"].exists() and not paths["active"].exists():
                os.replace(paths["backup"], paths["active"])
            raise
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    return info


def rollback_adapter(root=None):
    paths = model_paths(root)
    if not paths["backup"].is_dir():
        raise ValueError("No previous adapter backup is available.")
    temporary = paths["models"] / "adapter.rollback-temp"
    if temporary.exists():
        shutil.rmtree(temporary)
    if paths["active"].exists():
        os.replace(paths["active"], temporary)
    os.replace(paths["backup"], paths["active"])
    if temporary.exists():
        os.replace(temporary, paths["backup"])
    return str(paths["active"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("validate", help="Check a downloaded adapter without installing it")
    check.add_argument("source")
    install = sub.add_parser("install", help="Install an explicitly selected adapter")
    install.add_argument("source")
    rollback = sub.add_parser("rollback", help="Restore the previous adapter")
    args = parser.parse_args()
    try:
        if args.command == "validate":
            print(json.dumps(validate_adapter(args.source), ensure_ascii=False, indent=2))
        elif args.command == "install":
            result = install_adapter(args.source)
            print("Adapter installed. Base model was not replaced.")
            print(json.dumps(result, ensure_ascii=False, indent=2))
        elif args.command == "rollback":
            print(f"Previous adapter restored: {rollback_adapter()}")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Adapter operation refused: {exc}") from exc


if __name__ == "__main__":
    main()
