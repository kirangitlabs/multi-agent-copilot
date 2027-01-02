"""PyTorch + Hugging Face PEFT/LoRA training pipeline for the query router."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from copilot.common import utc_now_iso


@dataclass(frozen=True)
class LoRAConfigSpec:
    """Hyperparameters for LoRA adapter fine-tuning."""

    base_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    output_dir: str = "artifacts/router_lora"
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "v_proj")
    epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-4
    max_length: int = 256


def _build_base_report(
    train_records: list[dict[str, str]],
    val_records: list[dict[str, str]],
    spec: LoRAConfigSpec,
) -> dict[str, Any]:
    """Assemble metadata common to dry-run and trained LoRA reports."""
    label_counts: dict[str, int] = {}
    for rec in train_records:
        label_counts[rec["label"]] = label_counts.get(rec["label"], 0) + 1
    return {
        "generated_at": utc_now_iso(),
        "config": asdict(spec),
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "train_label_distribution": label_counts,
        "sample_prompt": train_records[0]["prompt"] if train_records else "",
    }


def _run_hf_training(
    train_records: list[dict[str, str]],
    val_records: list[dict[str, str]],
    spec: LoRAConfigSpec,
) -> dict[str, Any]:
    """Load base model, apply LoRA adapter, train with Hugging Face Trainer, and save adapter."""
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError("ML dependencies missing. Install with: pip install -e '.[ml]'") from exc

    tokenizer = AutoTokenizer.from_pretrained(spec.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        spec.base_model, torch_dtype=torch.float16 if use_cuda else torch.float32
    )
    lora_cfg = LoraConfig(
        r=spec.lora_r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        target_modules=list(spec.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    def tokenize_fn(batch: dict[str, list[str]]) -> Any:
        return tokenizer(
            batch["text"], truncation=True, max_length=spec.max_length, padding="max_length"
        )

    train_ds = Dataset.from_list(train_records).map(tokenize_fn, batched=True)
    val_ds = Dataset.from_list(val_records).map(tokenize_fn, batched=True)
    output_dir = Path(spec.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=spec.batch_size,
        per_device_eval_batch_size=spec.batch_size,
        learning_rate=spec.learning_rate,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=5,
        fp16=use_cuda,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    train_out = trainer.train()
    eval_out = trainer.evaluate()
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    return {
        "status": "trained",
        "device": "cuda" if use_cuda else "cpu",
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round((trainable / total) * 100, 4) if total else 0.0,
        "train_loss": round(float(train_out.training_loss), 4),
        "eval_loss": round(float(eval_out.get("eval_loss", 0.0)), 4),
        "adapter_path": str(output_dir),
    }


def train_router_lora(
    train_records: list[dict[str, str]],
    val_records: list[dict[str, str]],
    spec: LoRAConfigSpec,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Run LoRA fine-tuning (or validate config and dataset when dry_run=True)."""
    base_report = _build_base_report(train_records, val_records, spec)
    if dry_run:
        return {
            **base_report,
            "status": "dry_run_validated",
            "note": (
                "Dataset and LoRA configuration validated. "
                "Re-run with --train (GPU recommended) to fit adapter weights."
            ),
        }
    return {**base_report, **_run_hf_training(train_records, val_records, spec)}
