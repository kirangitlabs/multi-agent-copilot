"""Build stratified router dataset and optionally run LoRA/PEFT fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

from copilot.common import write_json_report
from copilot.config import Settings
from copilot.eval import load_benchmark_questions
from copilot.ml import LoRAConfigSpec, build_router_splits, save_jsonl, train_router_lora


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Prepare and optionally train LoRA router adapter."
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output-dir", type=str, default="artifacts/router_lora")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Run actual PyTorch/PEFT LoRA training (default is --dry-run validation).",
    )
    return parser.parse_args()


def main() -> None:
    """Save JSONL splits and execute dry-run or full LoRA training."""
    args = parse_args()
    settings = Settings()
    questions = load_benchmark_questions(settings.docs_dir / "data_card.md")
    train_records, val_records = build_router_splits(questions)

    ml_dir = settings.processed_data_dir / "router_lora"
    train_path = save_jsonl(train_records, Path(ml_dir / "train.jsonl"))
    val_path = save_jsonl(val_records, Path(ml_dir / "val.jsonl"))

    spec = LoRAConfigSpec(
        base_model=args.base_model,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )
    report = train_router_lora(
        train_records=train_records,
        val_records=val_records,
        spec=spec,
        dry_run=not args.train,
    )
    report["train_jsonl"] = str(train_path)
    report["val_jsonl"] = str(val_path)

    out_path = write_json_report(settings.results_dir / "lora_report.json", report)

    print(f"LoRA pipeline status : {report['status']}")
    print(f"  Train / Val splits : {len(train_records)} / {len(val_records)}")
    print(f"  JSONL files        : {train_path}, {val_path}")
    print(f"  Report saved to    : {out_path}")


if __name__ == "__main__":
    main()
