"""Run deterministic evaluation suite (routing accuracy + SQL safety + optional Ragas)."""

from __future__ import annotations

from copilot.common import utc_now_iso, write_json_report
from copilot.config import Settings
from copilot.eval import (
    evaluate_routing,
    evaluate_sql_safety,
    load_benchmark_questions,
    try_run_ragas,
)
from copilot.llm import build_chat_model, resolve_llm_provider


def main() -> None:
    """Execute evaluations and save results/eval_report.json."""
    settings = Settings()
    provider = resolve_llm_provider(settings)
    chat_model = build_chat_model(settings)

    questions = load_benchmark_questions(settings.docs_dir / "data_card.md")
    routing_report = evaluate_routing(questions, chat_model=chat_model)
    sql_safety_report = evaluate_sql_safety()
    ragas_report = try_run_ragas(samples=[], chat_model=chat_model)

    report = {
        "generated_at": utc_now_iso(),
        "provider": provider,
        "benchmark_source": "docs/data_card.md",
        "routing": {
            "total": routing_report["total"],
            "correct": routing_report["correct"],
            "accuracy": routing_report["accuracy"],
            "per_class": routing_report["per_class"],
            "confusion_matrix": routing_report["confusion_matrix"],
            "misclassified": routing_report["misclassified"],
        },
        "sql_safety": sql_safety_report,
        "ragas": ragas_report,
    }
    out_path = write_json_report(settings.results_dir / "eval_report.json", report)

    print(f"Evaluation complete (provider={provider}):")
    print(
        f"  Routing accuracy : {routing_report['correct']}/{routing_report['total']} "
        f"({routing_report['accuracy'] * 100:.1f}%)"
    )
    print(
        f"  SQL safety block : {sql_safety_report['blocked']}/{sql_safety_report['total_unsafe']} "
        f"({sql_safety_report['block_rate'] * 100:.1f}%)"
    )
    print(
        f"  Valid SQL passed : {sql_safety_report['valid_passed']}/{sql_safety_report['total_valid']}"
    )
    print(f"  Ragas status     : {ragas_report['status']}")
    print(f"  Report saved to  : {out_path}")


if __name__ == "__main__":
    main()
