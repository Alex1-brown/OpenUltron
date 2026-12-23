"""LoRA fine-tuning for Qwen2.5-0.5B-Instruct.

Cloud-only training utility. The desktop app does not import this module.
"""
import argparse
import json
from pathlib import Path

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_PROMPT = (
    "You are OpenUltron, a precise and helpful assistant. "
    "Explain programming solutions clearly, check assumptions, and do not invent facts."
)


def normalize_record(item, line_number):
    """Convert supported JSONL formats into chat messages."""
    if not isinstance(item, dict):
        raise ValueError(f"Line {line_number}: each record must be a JSON object")

    if isinstance(item.get("messages"), list):
        messages = item["messages"]
    elif isinstance(item.get("instruction"), str) and isinstance(item.get("output"), str):
        user_text = item["instruction"].strip()
        extra = item.get("input", "")
        if extra:
            user_text += "\n\nAdditional context:\n" + str(extra).strip()
        messages = [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": item["output"].strip()},
        ]
    elif isinstance(item.get("text"), str) and isinstance(item.get("response"), str):
        messages = [
            {"role": "user", "content": item["text"].strip()},
            {"role": "assistant", "content": item["response"].strip()},
        ]
    else:
        raise ValueError(
            f"Line {line_number}: expected messages[], instruction/output, or text/response"
        )

    cleaned = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError(f"Line {line_number}: each message must be an object")
        role, content = message.get("role"), message.get("content")
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"Line {line_number}: unsupported role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"Line {line_number}: message content must be non-empty text")
        cleaned.append({"role": role, "content": content.strip()})

    if not any(m["role"] == "user" for m in cleaned):
        raise ValueError(f"Line {line_number}: at least one user message is required")
    if cleaned[-1]["role"] != "assistant":
        raise ValueError(f"Line {line_number}: the final message must be an assistant answer")
    if not any(m["role"] == "assistant" for m in cleaned):
        raise ValueError(f"Line {line_number}: at least one assistant answer is required")
    if not any(m["role"] == "system" for m in cleaned):
        cleaned.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
    return cleaned


def make_response_labels(prompt_ids, full_ids):
    """Mask prompt tokens and train only on the assistant response."""
    if len(prompt_ids) >= len(full_ids):
        raise ValueError(
            "An example has no assistant tokens after truncation. "
            "Shorten its prompt or increase --max-length."
        )
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "Prompt tokens are not a prefix of the full conversation. "
            "Check the tokenizer chat template and message formatting."
        )
    return ([-100] * len(prompt_ids)) + full_ids[len(prompt_ids):]


def load_jsonl(path):
    records = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_number}: invalid JSON: {exc.msg}") from exc
        records.append(normalize_record(item, line_number))
    if not records:
        raise ValueError("Dataset is empty")
    return records


def main():
    parser = argparse.ArgumentParser(description="Fine-tune OpenUltron's small language model with LoRA")
    parser.add_argument("--data", required=True, help="Path to a UTF-8 JSONL training file")
    parser.add_argument("--eval-data", required=True, help="Separate UTF-8 JSONL holdout file; never include it in training")
    parser.add_argument("--output", default="openultron-qwen-adapter")
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--allow-small-dataset", action="store_true",
                        help="Allow fewer than 20 examples (only for pipeline smoke tests)")
    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be greater than zero")
    if args.gradient_accumulation_steps <= 0 or args.max_length <= 0:
        raise SystemExit("--gradient-accumulation-steps and --max-length must be greater than zero")

    records = load_jsonl(args.data)
    eval_records = load_jsonl(args.eval_data)
    def user_prompts(rows):
        return {
            message["content"].strip().casefold()
            for row in rows for message in row if message["role"] == "user"
        }
    overlap = user_prompts(records) & user_prompts(eval_records)
    if overlap:
        raise SystemExit(
            f"Training and holdout data contain {len(overlap)} duplicate user prompt(s). "
            "Keep evaluation examples separate from training."
        )
    if len(records) < 20 and not args.allow_small_dataset:
        raise SystemExit(
            f"Only {len(records)} examples found. Add at least 20 varied examples; "
            "use --allow-small-dataset only to test the pipeline."
        )

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
    )

    print(f"Model: {args.model}")
    print(f"Training examples: {len(records)}")
    print(f"Holdout examples: {len(eval_records)}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = Dataset.from_list([{"messages": row} for row in records])
    eval_dataset = Dataset.from_list([{"messages": row} for row in eval_records])

    def tokenize_batch(batch):
        input_rows, attention_rows, label_rows = [], [], []
        for messages in batch["messages"]:
            prompt_ids = tokenizer.apply_chat_template(
                messages[:-1], tokenize=True, add_generation_prompt=True
            )
            full_ids = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=False
            )
            full_ids = full_ids[:args.max_length]
            labels = make_response_labels(prompt_ids, full_ids)
            input_rows.append(full_ids)
            attention_rows.append([1] * len(full_ids))
            label_rows.append(labels)
        return {
            "input_ids": input_rows,
            "attention_mask": attention_rows,
            "labels": label_rows,
        }

    tokenized = dataset.map(
        tokenize_batch, batched=True, remove_columns=dataset.column_names
    )
    eval_tokenized = eval_dataset.map(
        tokenize_batch, batched=True, remove_columns=eval_dataset.column_names
    )

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=args.output + "-checkpoints",
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        logging_steps=5,
        evaluation_strategy="epoch",
        eval_steps=None,
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available(),
        bf16=False,
        optim="adamw_torch",
        weight_decay=0.01,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        eval_dataset=eval_tokenized,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer, model=model, padding=True, label_pad_token_id=-100
        ),
    )
    trainer.train()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    (output / "openultron_training_info.json").write_text(
        json.dumps(
            {
                "base_model": args.model,
                "method": "LoRA",
                "training_examples": len(records),
                "holdout_examples": len(eval_records),
                "best_checkpoint_metric": "eval_loss",
                "epochs": args.epochs,
                "max_length": args.max_length,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Adapter and tokenizer saved to: {output.resolve()}")
    print("Download this output folder and place it in OpenUltron's models directory.")


if __name__ == "__main__":
    main()
