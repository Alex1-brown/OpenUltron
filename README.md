# OpenUltron

OpenUltron is an offline-first experimental desktop assistant built from small, inspectable Python components.

## Current features

- Small pure-Python intent classifier; no pretrained model download.
- Persistent learned weights in `~/.openultron/model_weights.json`.
- Local SQLite history and notes.
- Calculator, local clock, simple task planner.
- Skill draft generator with basic static checks; drafts are never auto-executed.
- Guarded Developer Mode workspaces for Python and starter Android projects, with allowlisted tasks and approval-gated Git operations.
- Windows executable build through GitHub Actions.

## Windows offline package

The Windows build workflow creates a ZIP containing the application, CPU inference runtime, and Qwen2.5-0.5B-Instruct model files. It is intended for a one-time download followed by local use without a model download or paid API. The model is about 1 GB before packaging, so the ZIP is large. Extract the complete folder and run `OpenUltron.exe`; do not move the executable away from its `models` directory. The first model response can take longer while the weights load into RAM. The build workflow runs a real inference smoke test before publishing the package.

The packaged model is the original instruction-tuned Qwen model, not a custom-trained OpenUltron model. LoRA fine-tuning remains optional and has not been performed by the build workflow.

## Run

Requires Python 3.10+.

```bash
python main.py
```

## Teach the assistant

In the chat, use one example at a time:

```text
обучить: greeting | добрый вечер
обучить: help | покажи доступные команды
обучить: time | скажи текущее время
обучить: calculate | вычисли 45 умножить на 2
```

Supported labels: `greeting`, `help`, `time`, `calculate`. Training examples are saved locally and remain after restart. Add several varied examples per label. This is supervised intent classification, not training a general conversational language model. Poor or contradictory examples can reduce accuracy.

## Train from a dataset

Create a UTF-8 JSONL file with one record per line:

```json
{"text":"доброе утро","label":"greeting"}
{"text":"какие команды доступны","label":"help"}
{"text":"сколько сейчас времени","label":"time"}
{"text":"посчитай 17 плюс 25","label":"calculate"}
```

Then run:

```bash
python train_intents.py training_examples.jsonl
```

The same script can run on a local computer, Google Colab, or Kaggle Notebook. This current model is CPU-friendly; a cloud GPU is not needed. Cloud notebooks are useful for experiments with larger datasets or future neural-network versions, but their free compute quotas and availability can change. Do not upload private conversations or personal data to public notebooks.

## Model evaluation and cloud training

A fixed bilingual holdout benchmark lives in `benchmarks/heldout.jsonl`. Run it against the base model and again against a candidate adapter, saving separate result files:

```bash
python -m openultron.benchmarks.evaluate_model --cases benchmarks/heldout.jsonl --output base-results.json
```

The benchmark covers instruction following, logic, arithmetic, Python, algorithms, Russian/English behavior, context separation, uncertainty, debugging, and safe tool use. Keyword coverage is only a weak heuristic; review the saved answers manually. Never train on the held-out benchmark.

Original starter training examples and a separate holdout set are in `training/`. The LoRA trainer now requires both `--data` and `--eval-data`, rejects duplicate user prompts across the two files, evaluates at each epoch, and restores the checkpoint with the best holdout loss. Example:

```bash
python openultron/cloud_training/train_lora.py --data training/openultron_seed_train.jsonl --eval-data training/openultron_seed_eval.jsonl --output openultron-qwen-adapter
```

The optional cloud workflow and its safety rules are documented in [cloud_training/README.md](openultron/cloud_training/README.md), with a ready-to-import Kaggle notebook at [cloud_training/OpenUltron_Kaggle_LoRA.ipynb](openultron/cloud_training/OpenUltron_Kaggle_LoRA.ipynb). For an optional command-line connection, see [KAGGLE_CLI.md](openultron/cloud_training/KAGGLE_CLI.md): it prepares a private Kaggle dataset and GPU notebook, then provides separate explicit commands to upload, launch, check status, and download results. Preparation does not upload files or start training. It produces a LoRA adapter, not a standalone model. The base model remains required. Review the model card and license before redistribution.

## Optional offline language model

The cloud LoRA training workflow is separate from the desktop prototype. For local inference, place the complete Qwen2.5-0.5B-Instruct files in `openultron/models/base/`. A LoRA adapter in `openultron/models/adapter/` is optional; the base instruction model can run without fine-tuning. The runtime uses `local_files_only=True`: it does not download weights or contact a model service. Without the base model, the lightweight command assistant continues to work as before.

## Developer Mode: Python, Android Studio, and GitHub

Developer Mode creates project folders under `~/.openultron/workspaces/` (inside the current user's home folder). It can create a basic Python workspace or a starter Android project using Java and Gradle Kotlin DSL.

Commands in the OpenUltron chat:

```text
dev: help
dev: create my_python_app python
dev: create my_android_app android
dev: files my_android_app
dev: read my_python_app src/main.py
dev: write my_python_app src/main.py :: print("Hello")
dev: approve-write my_python_app src/main.py :: print("Updated")
dev: generate my_python_app src/helper.py :: Create a function that validates email syntax
dev: revise my_python_app src/main.py :: Add argument parsing
dev: approve-revision my_python_app src/main.py
dev: test my_python_app
dev: approve test my_python_app
dev: approve compile my_python_app
dev: git-status my_python_app
dev: git-remote my_python_app
dev: approve git-init my_python_app
dev: approve git-fetch my_python_app
dev: approve git-pull my_python_app
dev: approve git-push my_python_app
dev: open-android-studio my_android_app
dev: approve android-test my_android_app
dev: approve android-build my_android_app
```

Writing a new file is limited to the selected workspace; replacing an existing file requires the explicit `approve-write` command. With the local language model installed, `generate` can draft a new file and `revise` writes a separate `.proposal` file; the original remains unchanged until `approve-revision` is used. Generated code must be reviewed and tested. Paths are checked against the workspace root. The command runner uses a fixed allowlist, argument arrays, no shell, and timeouts. Git push, pull, fetch, repository initialization, tests, and builds require separate explicit approval. Push uses the configured Git remote and never force-pushes.

Android Studio integration opens the selected project in the installed Windows IDE when it can be located. Android build/test tasks use the project's Gradle wrapper, or a Gradle executable on PATH. A working Android SDK and JDK 17 are still required; the starter project does not bundle Android Studio, the SDK, or a Gradle wrapper. GitHub is a remote repository and CI service, not a local IDE: connect a remote to the workspace with Git, review changes, then explicitly approve push. GitHub Actions can run CI after a push.

**Security boundary:** workspace path checks and command allowlists reduce accidental damage, but they are not an OS-level sandbox. Running Python tests or Gradle builds executes project code. Only run tasks on projects you trust. The current Developer Mode does not grant the language model unrestricted shell access and does not silently publish releases.

## Safety and scope

The skill generator creates draft files only. Static checks are not a secure sandbox, so untrusted generated code must not be executed. Developer Mode is also not an OS-level sandbox; review projects before running tests or builds. Developer Mode is also not an OS-level sandbox; review projects before running tests or builds. OpenUltron is an early hybrid prototype, not a self-aware system or a ChatGPT-level LLM. Its current model learns a small set of intent labels from examples; it does not learn broad world knowledge or generate fluent open-ended answers.

## Cloud training requests and adapter updates

OpenUltron keeps the desktop runtime offline. The optional cloud-training queue records a proposed job locally; it does not upload files or start a GPU. A user must inspect the dataset and explicitly approve the request before a manual export manifest can be created. Provider upload and payment confirmation remain manual until a provider integration is separately implemented and authorized.

After a cloud run, download only the adapter output folder (not the whole app or base model). Validate it, evaluate it against the fixed holdout benchmark, then explicitly install it:

```bash
python -m openultron.model_updates validate /path/to/openultron-qwen-adapter
python -m openultron.benchmarks.evaluate_model --cases benchmarks/heldout.jsonl --adapter-dir /path/to/openultron-qwen-adapter --output candidate-results.json
python -m openultron.model_updates install /path/to/openultron-qwen-adapter
```

The installer keeps the previous adapter in `models/adapter.previous`; restore it with `python -m openultron.model_updates rollback`. The base model in `models/base` is never replaced. The adapter must match Qwen2.5-0.5B-Instruct. Installing an adapter requires a local copy of that adapter; only the adapter is transferred for each update.


## Memory backup and restore

Conversation history and notes can be backed up safely with SQLite's online
backup API. Create a backup with:

```bash
python -m openultron.memory_backup backup
```

Restore with:

```bash
python -m openultron.memory_backup restore ./openultron-memory.bak
```

Before replacing an existing database, restore keeps a timestamped safety
copy. Backups contain private conversations and notes: keep them secure and
never commit them to Git. See
[the backup guide](openultron/cloud_training/MEMORY_BACKUP.md) for details.
