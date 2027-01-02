"""Unit tests for benchmark loading, evaluation helpers, and LoRA dry-run pipeline."""

from pathlib import Path

from copilot.eval import (
    evaluate_routing,
    evaluate_sql_safety,
    load_benchmark_questions,
    try_run_ragas,
)
from copilot.ml import LoRAConfigSpec, build_router_splits, train_router_lora


def test_load_benchmark_questions_loads_30_balanced_items() -> None:
    """docs/data_card.md should yield 10 docs, 10 sql, and 10 both questions."""
    questions = load_benchmark_questions(Path("docs/data_card.md"))
    assert len(questions) == 30
    assert sum(1 for q in questions if q.expected_route == "docs") == 10
    assert sum(1 for q in questions if q.expected_route == "sql") == 10
    assert sum(1 for q in questions if q.expected_route == "both") == 10


def test_evaluate_routing_and_sql_safety() -> None:
    """Routing and SQL safety evaluators should return structured metrics."""
    questions = load_benchmark_questions(Path("docs/data_card.md"))
    routing = evaluate_routing(questions, chat_model=None)
    assert routing["total"] == 30
    assert 0.0 <= routing["accuracy"] <= 1.0

    safety = evaluate_sql_safety()
    assert safety["blocked"] == safety["total_unsafe"]
    assert safety["valid_passed"] == safety["total_valid"]


def test_try_run_ragas_skips_cleanly_without_llm() -> None:
    """Ragas should explicitly report skipped instead of faking scores."""
    res = try_run_ragas(samples=[], chat_model=None)
    assert res["status"] == "skipped"


def test_lora_splits_and_dry_run() -> None:
    """Stratified split and dry-run should succeed without GPU or weights."""
    questions = load_benchmark_questions(Path("docs/data_card.md"))
    train, val = build_router_splits(questions, val_ratio=0.2, seed=42)
    assert len(train) + len(val) == 30
    assert {r["label"] for r in train} == {"docs", "sql", "both"}
    assert {r["label"] for r in val} == {"docs", "sql", "both"}

    report = train_router_lora(train, val, LoRAConfigSpec(), dry_run=True)
    assert report["status"] == "dry_run_validated"
