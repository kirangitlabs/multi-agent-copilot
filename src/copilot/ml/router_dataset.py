"""Dataset builder for LoRA/PEFT fine-tuning of the docs/sql/both router."""

from __future__ import annotations

import json
import random
from pathlib import Path

from copilot.eval.benchmark import BenchmarkQuestion

ROUTER_INSTRUCTION = (
    "Classify the financial analysis question into exactly one route: "
    "`docs` (10-K qualitative disclosures), `sql` (PostgreSQL quantitative metrics), "
    "or `both` (combined quantitative + 10-K explanation)."
)


def format_training_example(question: str, label: str) -> dict[str, str]:
    """Format one supervised fine-tuning example for causal LM LoRA training."""
    prompt = f"### Instruction:\n{ROUTER_INSTRUCTION}\n\n### Question:\n{question}\n\n### Route:\n"
    return {
        "question": question,
        "label": label,
        "prompt": prompt,
        "completion": label,
        "text": f"{prompt}{label}",
    }


def build_router_splits(
    questions: list[BenchmarkQuestion],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Create a stratified train/validation split across docs/sql/both classes."""
    rng = random.Random(seed)
    by_label: dict[str, list[BenchmarkQuestion]] = {}
    for q in questions:
        by_label.setdefault(q.expected_route, []).append(q)

    train: list[dict[str, str]] = []
    val: list[dict[str, str]] = []
    for label in sorted(by_label):
        bucket = list(by_label[label])
        rng.shuffle(bucket)
        val_count = max(1, round(len(bucket) * val_ratio)) if len(bucket) > 1 else 0
        for item in bucket[:val_count]:
            val.append(format_training_example(item.question, item.expected_route))
        for item in bucket[val_count:]:
            train.append(format_training_example(item.question, item.expected_route))

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def save_jsonl(records: list[dict[str, str]], output_path: Path) -> Path:
    """Write dataset records to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return output_path
