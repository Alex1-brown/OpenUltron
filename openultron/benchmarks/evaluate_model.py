"""Run a reproducible local-LLM benchmark and save raw answers for human review.

Keyword coverage is a weak heuristic, not an automatic proof of correctness.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
from openultron.local_llm import LocalLLM


def load_cases(path):
    cases = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Line {number}: expected an object with a prompt")
        if not isinstance(item.get("category"), str):
            raise ValueError(f"Line {number}: category is required")
        terms = item.get("expected_terms", [])
        if not isinstance(terms, list) or not all(isinstance(x, str) for x in terms):
            raise ValueError(f"Line {number}: expected_terms must be a list of strings")
        cases.append(item)
    if not cases:
        raise ValueError("Benchmark contains no cases")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="benchmarks/heldout.jsonl")
    parser.add_argument("--output", default="benchmark-results.json")
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--base-model-dir", default=None)
    parser.add_argument("--adapter-dir", default=None)
    args = parser.parse_args()
    cases = load_cases(args.cases)
    model = LocalLLM(base_model_dir=args.base_model_dir, adapter_dir=args.adapter_dir)
    results = []
    totals = defaultdict(lambda: {"cases": 0, "keyword_hits": 0, "keyword_total": 0})
    for index, case in enumerate(cases, 1):
        answer = model.generate(case["prompt"], max_new_tokens=args.max_new_tokens)
        expected = [term.casefold() for term in case.get("expected_terms", [])]
        folded = answer.casefold()
        hits = [term for term in expected if term in folded]
        stats = totals[case["category"]]
        stats["cases"] += 1
        stats["keyword_hits"] += len(hits)
        stats["keyword_total"] += len(expected)
        results.append({
            "id": case.get("id", str(index)), "category": case["category"],
            "prompt": case["prompt"], "answer": answer,
            "expected_terms": expected, "matched_terms": hits,
            "keyword_coverage": round(len(hits) / len(expected), 3) if expected else None,
            "human_review": "pending",
        })
        print(f"[{index}/{len(cases)}] {case['category']}: {case.get('id', index)}")
    summary = {
        key: {**value, "keyword_coverage": round(value["keyword_hits"] / value["keyword_total"], 3)
              if value["keyword_total"] else None}
        for key, value in totals.items()
    }
    payload = {
        "notice": "Keyword coverage is a weak heuristic, not a correctness or intelligence score. Review every answer.",
        "base_model": str(model.base_model_dir), "adapter": str(model.adapter_dir),
        "summary": summary, "results": results,
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Raw answers saved to {args.output}")


if __name__ == "__main__":
    main()
