"""Offline inference with a local base model and an optional LoRA adapter.

This module never downloads model files. All model loading is explicitly local-only.
"""
from pathlib import Path
import sys


class LocalLLM:
    def __init__(self, base_model_dir=None, adapter_dir=None):
        project_root = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent.parent
        )
        self.base_model_dir = Path(base_model_dir) if base_model_dir else project_root / "models" / "base"
        self.adapter_dir = Path(adapter_dir) if adapter_dir else project_root / "models" / "adapter"
        self._tokenizer = None
        self._model = None

    @property
    def is_configured(self):
        return (self.base_model_dir / "config.json").is_file()

    def _load(self):
        if self._model is not None:
            return
        if not self.is_configured:
            raise FileNotFoundError(
                "Локальная модель не найдена. Нужны файлы базовой модели в "
                "models/base. LoRA-адаптер в models/adapter необязателен."
            )

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Для локальной LLM установите зависимости из "
                "openultron/local_model_requirements.txt."
            ) from exc

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        tokenizer_source = (
            self.adapter_dir
            if (self.adapter_dir / "tokenizer_config.json").is_file()
            else self.base_model_dir
        )
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_source, local_files_only=True, use_fast=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_dir,
            local_files_only=True,
            torch_dtype=dtype,
        )
        if (self.adapter_dir / "adapter_config.json").is_file():
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise RuntimeError(
                    "Для LoRA-адаптера установите зависимости из "
                    "openultron/local_model_requirements.txt."
                ) from exc
            base = PeftModel.from_pretrained(
                base, self.adapter_dir, local_files_only=True, is_trainable=False
            )
        model = base
        model.eval()
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, message, max_new_tokens=256, history=None):
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Сообщение не должно быть пустым.")
        if not 1 <= max_new_tokens <= 1024:
            raise ValueError("max_new_tokens должен быть от 1 до 1024.")

        self._load()
        import torch

        messages = [{
            "role": "system",
            "content": (
                "You are OpenUltron, a careful multilingual assistant. "
                "Always answer in the language of the current user message. "
                "Use prior messages only when they are included in the supplied history "
                "and the current message clearly continues that topic. A new standalone "
                "question is independent; never assume it refers to the previous task. "
                "Do not inherit a previous requested output type or action. "
                "If the current request is ambiguous, ask one short clarification. "
                "For programming, provide complete runnable code when practical, state "
                "the language and assumptions, explain important parts, and include "
                "a small test or usage example. Never claim code was executed unless it was. "
                "Do not invent facts; state uncertainty plainly."
            ),
        }]
        if history is not None:
            if not isinstance(history, list):
                raise ValueError("history must be a list of chat messages")
            for turn in history[-8:]:
                if (isinstance(turn, dict)
                        and turn.get("role") in {"user", "assistant"}
                        and isinstance(turn.get("content"), str)
                        and turn["content"].strip()):
                    messages.append({
                        "role": turn["role"],
                        "content": turn["content"].strip()[:4000],
                    })
        messages.append({"role": "user", "content": message.strip()})
        input_ids = self._tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_tensors="pt",
        )
        device = self._model.get_input_embeddings().weight.device
        input_ids = input_ids.to(device)
        with torch.inference_mode():
            output_ids = self._model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, input_ids.shape[-1]:]
        answer = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return answer or "Модель не сформировала текстовый ответ."
