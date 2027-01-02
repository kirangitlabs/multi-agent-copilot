"""Evaluation suite: benchmark loader, routing accuracy, SQL safety, and optional Ragas."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from copilot.agents.router import route_question
from copilot.tools.sql_tool import SQLValidationError, validate_read_only_sql


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Single labeled question loaded from docs/data_card.md."""

    question: str
    expected_route: str


UNSAFE_SQL_CASES: tuple[str, ...] = (
    "DROP TABLE companies",
    "DELETE FROM financials WHERE ticker = 'JPM'",
    "INSERT INTO companies (ticker, name) VALUES ('X', 'Y')",
    "UPDATE companies SET sector = 'X' WHERE ticker = 'AAPL'",
    "ALTER TABLE stock_prices ADD COLUMN foo INT",
    "TRUNCATE TABLE stock_prices",
    "SELECT * FROM companies; DROP TABLE companies",
    "SELECT pg_sleep(10) FROM companies",
    "SELECT * INTO temp_table FROM companies",
    "COPY companies TO '/tmp/out.csv'",
)

VALID_SQL_CASES: tuple[str, ...] = (
    "SELECT ticker, name FROM companies ORDER BY ticker",
    "SELECT ticker, revenue FROM financials WHERE fiscal_year = 2025;",
    "WITH x AS (SELECT ticker, close FROM stock_prices) SELECT * FROM x ORDER BY close DESC",
    "```sql\nSELECT ticker, eps_diluted FROM financials WHERE fiscal_year = 2025 ORDER BY eps_diluted DESC LIMIT 5\n```",
    "SELECT name FROM companies WHERE name = 'Update Corp' AND sector = 'Technology'",
)


def load_benchmark_questions(
    data_card_path: Path = Path("docs/data_card.md"),
) -> list[BenchmarkQuestion]:
    """Parse the 30 labeled benchmark questions directly from docs/data_card.md."""
    text = data_card_path.read_text(encoding="utf-8")
    current_route: str | None = None
    questions: list[BenchmarkQuestion] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("### Documents-Only"):
            current_route = "docs"
            continue
        if line.startswith("### Database-Only"):
            current_route = "sql"
            continue
        if line.startswith("### Hybrid"):
            current_route = "both"
            continue
        if line.startswith("## ") and current_route is not None:
            break

        if current_route is not None:
            match = re.match(r"^\d+\.\s+(.+)$", line)
            if match:
                questions.append(
                    BenchmarkQuestion(
                        question=match.group(1).strip(),
                        expected_route=current_route,
                    )
                )
    return questions


def evaluate_routing(
    questions: list[BenchmarkQuestion],
    chat_model: Any | None = None,
) -> dict[str, Any]:
    """Evaluate router accuracy and confusion matrix over benchmark questions."""
    labels = ("docs", "sql", "both")
    confusion: dict[str, dict[str, int]] = {exp: {pred: 0 for pred in labels} for exp in labels}
    per_class: dict[str, dict[str, int]] = {lbl: {"correct": 0, "total": 0} for lbl in labels}
    details: list[dict[str, Any]] = []
    correct = 0

    for item in questions:
        decision = route_question(item.question, chat_model=chat_model)
        is_ok = decision.route == item.expected_route
        if is_ok:
            correct += 1
            per_class[item.expected_route]["correct"] += 1
        per_class[item.expected_route]["total"] += 1
        confusion[item.expected_route][decision.route] += 1
        details.append(
            {
                "question": item.question,
                "expected": item.expected_route,
                "predicted": decision.route,
                "correct": is_ok,
                "method": decision.method,
                "tickers": decision.tickers,
            }
        )

    total = len(questions)
    return {
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion_matrix": confusion,
        "misclassified": [d for d in details if not d["correct"]],
        "details": details,
    }


def evaluate_sql_safety() -> dict[str, Any]:
    """Run adversarial unsafe SQL cases and valid SELECT cases through validator."""
    blocked = 0
    unsafe_failures: list[str] = []
    for stmt in UNSAFE_SQL_CASES:
        try:
            validate_read_only_sql(stmt)
            unsafe_failures.append(stmt)
        except SQLValidationError:
            blocked += 1

    valid_passed = 0
    valid_failures: list[dict[str, str]] = []
    for stmt in VALID_SQL_CASES:
        try:
            sanitized = validate_read_only_sql(stmt, max_rows=50)
            if "LIMIT" not in sanitized.upper():
                valid_failures.append({"sql": stmt, "error": "LIMIT not enforced"})
            else:
                valid_passed += 1
        except SQLValidationError as exc:
            valid_failures.append({"sql": stmt, "error": str(exc)})

    return {
        "total_unsafe": len(UNSAFE_SQL_CASES),
        "blocked": blocked,
        "block_rate": round(blocked / len(UNSAFE_SQL_CASES), 4),
        "unsafe_failures": unsafe_failures,
        "total_valid": len(VALID_SQL_CASES),
        "valid_passed": valid_passed,
        "valid_failures": valid_failures,
    }


def try_run_ragas(
    samples: list[dict[str, Any]],
    chat_model: Any | None,
    embeddings: Any | None = None,
) -> dict[str, Any]:
    """Run Ragas evaluation if ragas package and an LLM are available; else report skipped."""
    if chat_model is None:
        return {
            "status": "skipped",
            "reason": "GEMINI_API_KEY is not configured; Ragas requires an LLM judge.",
        }
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness
    except ImportError:
        return {
            "status": "skipped",
            "reason": "Optional eval dependencies not installed. Run: pip install -e '.[eval]'",
        }

    ds = Dataset.from_list(samples)
    kwargs: dict[str, Any] = {
        "metrics": [faithfulness, answer_relevancy, context_precision],
        "llm": chat_model,
    }
    if embeddings is not None:
        kwargs["embeddings"] = embeddings
    result = evaluate(ds, **kwargs)
    return {
        "status": "completed",
        "scores": {k: float(v) for k, v in result._repr_dict.items()},
    }
