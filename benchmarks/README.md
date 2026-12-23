# OpenUltron evaluation benchmark

`heldout.jsonl` is an evaluation-only set. Do not include it in LoRA training. It covers Russian and English instruction following, logic, arithmetic, Python, algorithms, memory/context separation, uncertainty, debugging, and safe tool use.

Run after installing the local model and dependencies:

```bash
python -m openultron.benchmarks.evaluate_model --cases benchmarks/heldout.jsonl --output benchmark-results.json
```

The runner stores every raw answer. Its keyword coverage is only a weak heuristic and must not be reported as an intelligence score. Review each answer for correctness, reasoning, completeness, language quality, and instruction compliance. Keep a copy of the same benchmark when comparing base and adapter versions.

Never put private conversations, credentials, or personal records in public training/evaluation files.
