# Kaggle CLI bridge (free-tier workflow)

This bridge adds an optional, user-controlled connection from a local OpenUltron checkout to Kaggle's free notebook service. Kaggle may or may not provide a GPU at a given time; quotas, session duration, and accelerator availability are controlled by Kaggle.

## One-time setup

1. Create/sign in to a Kaggle account and accept the Qwen model card/license terms if required.
2. In Kaggle account settings, create an API token. Install the Kaggle CLI and configure its credentials using Kaggle's official instructions. Keep the token private; never commit kaggle.json or paste it into OpenUltron.
3. Install the Kaggle CLI in the Python environment: `pip install kaggle`.
4. Confirm the CLI is authenticated: `kaggle kernels list`.

Official references: https://github.com/Kaggle/kaggle-api and https://www.kaggle.com/docs/api

## Prepare a job locally

Use separate, reviewed JSONL files. The evaluation set must not overlap the training prompts. Do not upload private chat histories, passwords, personal data, or copyrighted material without permission.

```bash
python -m openultron.cloud_training.kaggle_bridge prepare \
  --data training/openultron_seed_train.jsonl \
  --eval-data training/openultron_seed_eval.jsonl \
  --username YOUR_KAGGLE_USERNAME
```

This only creates a local staging folder. It does not contact Kaggle.

## Upload and launch (explicit actions)

Inspect `kaggle-openultron-job/dataset` and `kaggle-openultron-job/kernel` first. Then run the two separate commands:

```bash
python -m openultron.cloud_training.kaggle_bridge upload-data
python -m openultron.cloud_training.kaggle_bridge launch
```

The dataset metadata marks the dataset private. The kernel requests a GPU and internet access because it must fetch the base model and install dependencies. Kaggle may reject or queue the job if free GPU quota is unavailable. Uploading a dataset and launching a kernel are separate network actions, and neither is performed by `prepare`.

## Monitor and retrieve

```bash
python -m openultron.cloud_training.kaggle_bridge status --kernel YOUR_KAGGLE_USERNAME/openultron-free-lora
python -m openultron.cloud_training.kaggle_bridge download --kernel YOUR_KAGGLE_USERNAME/openultron-free-lora
```

The downloaded adapter is only a candidate. Run the local adapter validation and held-out benchmark before installation:

```bash
python -m openultron.model_updates validate openultron-kaggle-output/openultron-qwen-adapter
python -m openultron.benchmarks.evaluate_model --cases benchmarks/heldout.jsonl --adapter-dir openultron-kaggle-output/openultron-qwen-adapter --output candidate-results.json
```

Install only after reviewing the results:

```bash
python -m openultron.model_updates install openultron-kaggle-output/openultron-qwen-adapter
```

## Limitations

- This is a Kaggle CLI bridge, not an always-on cloud service. The user initiates upload and launch and can check status/download when desired.
- Free GPU capacity and quotas are not guaranteed. Kaggle may interrupt sessions; save outputs before the session ends.
- Kaggle API authentication is configured outside OpenUltron. Credentials are never stored in this repository.
- The base model remains required locally. Each successful run transfers only the adapter back to the PC.
- No paid provider is configured. No automatic payment or background upload exists.
