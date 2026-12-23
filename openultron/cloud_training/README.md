# Cloud fine-tuning for OpenUltron

This optional workflow fine-tunes **Qwen/Qwen2.5-0.5B-Instruct** with LoRA on a cloud GPU.
It does not replace OpenUltron's Python reasoning, memory, or skill modules.

## Why this model

- Small enough to be a practical first experiment.
- Instruction-tuned for chat rather than a base-only completion model.
- Supports multilingual text, including Russian and English, but quality varies by language and task.
- The model is not a specialist coding model and will not match a large assistant on difficult software engineering.

Check the model card and license before redistribution:
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct

## Cloud workflow (Kaggle)

1. Open https://www.kaggle.com/code and create a notebook.
2. In notebook Settings, select an available GPU accelerator. Free GPU availability and quotas can change.
3. Prepare two UTF-8 JSONL files: a training file with at least 20 varied examples and a separate holdout file. The repository includes starter files in `training/`; keep the evaluation file out of the training dataset.
4. Upload both files to a private Kaggle dataset, then add it to the notebook using **Add Input**. Do not upload private chat history or secrets.
5. Clone this public repository in a notebook cell:

   \`\`\`bash
   !git clone https://github.com/Alex1-brown/OpenUltron.git /kaggle/working/OpenUltron
   \`\`\`

6. Install the pinned training dependencies:

   \`\`\`bash
   !pip install -r /kaggle/working/OpenUltron/openultron/cloud_training/requirements.txt
   \`\`\`

7. Find the dataset path in the notebook's \`/kaggle/input\` directory and run:

   \`\`\`bash
   !python /kaggle/working/OpenUltron/openultron/cloud_training/train_lora.py \
     --data /kaggle/input/YOUR_DATASET/openultron_seed_train.jsonl \
     --eval-data /kaggle/input/YOUR_DATASET/openultron_seed_eval.jsonl \
     --output /kaggle/working/openultron-qwen-adapter \
   \`\`\`

8. Download the \`openultron-qwen-adapter\` output folder from the notebook's output files. Keep it private if the dataset contains private material.

## Dataset format

One JSON object per line. The simplest format is:

\`\`\`json
{"instruction":"Explain what a Python function is.","output":"A function is a reusable block of code..."}
{"instruction":"Как работает цикл for в Python?","output":"Цикл for последовательно перебирает элементы..."}
\`\`\`

For a conversation example, use:

\`\`\`json
{"messages":[{"role":"user","content":"What is a Python list?"},{"role":"assistant","content":"A list is an ordered, mutable collection..."}]}
\`\`\`

Use original or appropriately licensed material. Do not upload private conversations, passwords, personal records, or copyrighted books/articles without permission. Build balanced examples for conversation, Python, algorithms, logic, mathematics, and error correction. Include correct answers and explanations, not merely question-answer fragments.

## Important limitations

- LoRA adapts the model's response patterns; it does not reliably install a searchable encyclopedia into its weights.
- Use a separate local knowledge base (documents + retrieval) for facts that must be updated or cited.
- A 0.5B model is a baseline, not a ChatGPT replacement. Evaluate it on held-out prompts before integrating it.
- This workflow saves a LoRA adapter, not a merged standalone model. The base model is still required at inference time.
- Cloud notebook sessions and free GPU quotas are limited and can change. Save outputs before the session ends.
- The existing desktop app remains unchanged until the adapter is separately integrated and tested.


## Other cloud GPU options

- **Kaggle Notebooks**: practical for experiments when a GPU accelerator is available; free availability and quotas can change.
- **Google Colab**: convenient notebook-based training, but free GPU access, runtime length, and availability are dynamic rather than guaranteed.
- **Runpod**: rented cloud GPUs for more predictable jobs; it is paid, metered by usage, and storage can add cost. Set a spending limit and stop the instance after training.

OpenUltron currently documents and prepares the Kaggle workflow; it does not yet connect to these providers through an API. The local app remains offline-first. Cloud training is an optional, explicitly approved maintenance action, not a background behavior.
