"""
BenchmarkRunner — orchestrates Approach A vs B vs C comparison.

Runs all three approaches against the test dataset, collects metrics,
computes FP reduction, and saves a BenchmarkReport to disk as JSON + CSV.

Usage
-----
    python -m backend.evaluation.benchmark --dataset data/synthetic_dataset/test.jsonl
    # or via Makefile:
    make benchmark
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path
from typing import Any

from backend.drift_detection.rule_engine import RuleEngine
from backend.evaluation.evaluator import Evaluator
from backend.evaluation.metrics import compare_approaches
from backend.evaluation.models import BenchmarkReport, MetricsSnapshot, Prediction
from backend.llm.reasoning_engine import LLMReasoningEngine
from backend.utils.logger import get_logger

logger = get_logger(__name__)

RESULTS_DIR = Path("backend/evaluation/results")


# ── BenchmarkRunner ───────────────────────────────────────────────────────────

class BenchmarkRunner:
    """
    Runs Approach A (rule-based), B (zero-shot LLM), and C (fine-tuned)
    against the test JSONL dataset and produces a BenchmarkReport.

    Parameters
    ----------
    dataset_path : str | Path
        Path to the test JSONL file (e.g. data/synthetic_dataset/test.jsonl).
    rule_engine : RuleEngine | None
        Shared rule engine instance.
    zero_shot_engine : LLMReasoningEngine | None
        Zero-shot LLM engine (Approach B).
    fine_tuned_engine : LLMReasoningEngine | None
        Fine-tuned LLM engine (Approach C). Skip if adapter not available.
    limit : int | None
        Cap number of test samples (useful for quick smoke runs).
    """

    def __init__(
        self,
        dataset_path: str | Path = "data/synthetic_dataset/test.jsonl",
        rule_engine: RuleEngine | None = None,
        zero_shot_engine: LLMReasoningEngine | None = None,
        fine_tuned_engine: LLMReasoningEngine | None = None,
        limit: int | None = None,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self._rule_engine = rule_engine or RuleEngine()
        self._zero_shot_engine = zero_shot_engine
        self._fine_tuned_engine = fine_tuned_engine
        self.limit = limit

    async def run(self) -> BenchmarkReport:
        """Run all configured approaches and return a BenchmarkReport."""
        t_start = time.monotonic()
        report = BenchmarkReport(
            dataset_path=str(self.dataset_path),
        )

        approaches: list[tuple[str, Evaluator]] = []

        # Approach A — always runs
        approaches.append((
            "rule_based",
            Evaluator("rule_based", rule_engine=self._rule_engine),
        ))

        # Approach B — zero-shot
        if self._zero_shot_engine:
            approaches.append((
                "zero_shot",
                Evaluator("zero_shot", llm_engine=self._zero_shot_engine),
            ))

        # Approach C — fine-tuned
        if self._fine_tuned_engine:
            approaches.append((
                "fine_tuned",
                Evaluator("fine_tuned", llm_engine=self._fine_tuned_engine),
            ))

        for approach_name, evaluator in approaches:
            logger.info("benchmark_running_approach", approach=approach_name)
            predictions, metrics = await evaluator.evaluate(
                self.dataset_path, split="test", limit=self.limit
            )
            report.approaches[approach_name] = metrics
            report.predictions[approach_name] = predictions
            report.n_test_samples = max(report.n_test_samples, metrics.n_samples)

        elapsed = time.monotonic() - t_start
        logger.info(
            "benchmark_complete",
            approaches=list(report.approaches.keys()),
            best=report.best_approach(),
            elapsed_s=round(elapsed, 1),
        )
        return report

    async def run_and_save(self, output_dir: Path | None = None) -> BenchmarkReport:
        """Run all approaches, save JSON + CSV reports, return the report."""
        report = await self.run()
        out_dir = Path(output_dir) if output_dir else RESULTS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        save_report(report, out_dir)
        return report


# ── Report persistence ────────────────────────────────────────────────────────

def save_report(report: BenchmarkReport, output_dir: Path) -> dict[str, Path]:
    """Save a BenchmarkReport as JSON, CSV, and Markdown table."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, Path] = {}

    # JSON — full report
    json_path = output_dir / "benchmark_report.json"
    json_path.write_text(
        report.model_dump_json(indent=2, exclude={"predictions"}),
        encoding="utf-8",
    )
    saved["json"] = json_path

    # CSV — summary rows
    csv_path = output_dir / "benchmark_summary.csv"
    rows = [snap.summary_row() for snap in report.approaches.values()]
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    saved["csv"] = csv_path

    # Markdown table — for dissertation appendix
    md_path = output_dir / "benchmark_table.md"
    md_path.write_text(report.to_markdown_table(), encoding="utf-8")
    saved["markdown"] = md_path

    # Per-class CSV
    pc_path = output_dir / "per_class_metrics.csv"
    pc_rows: list[dict] = []
    for approach, snap in report.approaches.items():
        for pc in snap.per_class:
            pc_rows.append({
                "approach": approach,
                "label": pc.label,
                "precision": pc.precision,
                "recall": pc.recall,
                "f1": pc.f1,
                "support": pc.support,
            })
    if pc_rows:
        with pc_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pc_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pc_rows)
    saved["per_class_csv"] = pc_path

    # Predictions CSV
    pred_path = output_dir / "predictions.csv"
    pred_rows: list[dict] = []
    for approach, preds in report.predictions.items():
        for p in preds:
            pred_rows.append({
                "approach": approach,
                "sample_id": p.sample_id,
                "true_label": p.true_label,
                "predicted_label": p.predicted_label,
                "correct": p.true_label == p.predicted_label,
                "confidence": p.confidence,
                "latency_ms": p.latency_ms,
            })
    if pred_rows:
        with pred_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(pred_rows[0].keys()))
            writer.writeheader()
            writer.writerows(pred_rows)
    saved["predictions_csv"] = pred_path

    logger.info("benchmark_report_saved", paths={k: str(v) for k, v in saved.items()})
    return saved


def load_report(json_path: str | Path) -> BenchmarkReport:
    """Load a previously saved BenchmarkReport from JSON."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return BenchmarkReport(**data)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark Approach A vs B vs C on the test JSONL dataset"
    )
    parser.add_argument(
        "--dataset",
        default="data/synthetic_dataset/test.jsonl",
        help="Path to test JSONL dataset",
    )
    parser.add_argument(
        "--output-dir",
        default="backend/evaluation/results",
        help="Directory to save benchmark reports",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap number of test samples (e.g. 50 for a quick smoke run)",
    )
    parser.add_argument(
        "--approach",
        choices=["all", "rule_based", "zero_shot", "fine_tuned"],
        default="all",
        help="Which approach(es) to benchmark",
    )
    args = parser.parse_args(argv)

    # Build engines based on --approach flag
    rule_engine = RuleEngine()
    zero_shot_engine = None
    fine_tuned_engine = None

    if args.approach in ("all", "zero_shot"):
        zero_shot_engine = LLMReasoningEngine(mode="zero_shot")

    if args.approach in ("all", "fine_tuned"):
        from backend.llm.inference import LoRAInference
        adapter = LoRAInference()
        if adapter.is_adapter_available():
            fine_tuned_engine = LLMReasoningEngine(mode="fine_tuned", _backend=adapter)
        else:
            print("Fine-tuned adapter not found — skipping Approach C. Run 'make train' first.")

    runner = BenchmarkRunner(
        dataset_path=args.dataset,
        rule_engine=rule_engine,
        zero_shot_engine=zero_shot_engine,
        fine_tuned_engine=fine_tuned_engine,
        limit=args.limit,
    )

    report = asyncio.run(runner.run_and_save(output_dir=Path(args.output_dir)))

    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(report.to_markdown_table())
    print(f"\nBest approach : {report.best_approach()}")
    targets = report.target_met()
    print(f"F1 > 0.87     : {'YES' if targets['macro_f1'] else 'NO'}")
    print(f"FP reduction  : {'YES' if targets['fp_reduction'] else 'NO'}")
    print(f"\nReports saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
