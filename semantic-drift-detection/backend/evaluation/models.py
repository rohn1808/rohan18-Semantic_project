"""Pydantic models for evaluation results and benchmark reports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


SEVERITY_LABELS = ["Critical", "High", "Medium", "Low"]


class PerClassMetrics(BaseModel):
    """Precision, recall, F1 for a single severity class."""

    label: str
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    support: int = 0


class MetricsSnapshot(BaseModel):
    """Full metric set for one approach on one dataset split."""

    approach: str                       # "rule_based" | "zero_shot" | "fine_tuned"
    split: str = "test"                 # "train" | "eval" | "test"
    n_samples: int = 0

    # Primary research metric
    macro_f1: float = 0.0

    # Standard classification metrics
    accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0

    # Per-class breakdown
    per_class: list[PerClassMetrics] = Field(default_factory=list)

    # False positive analysis
    false_positive_rate: float = 0.0    # FPR averaged across classes
    false_positive_count: int = 0
    false_negative_count: int = 0

    # Runtime
    avg_latency_ms: float = 0.0
    total_latency_ms: float = 0.0

    # Raw confusion matrix [true_label][pred_label]
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)

    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def fp_reduction_vs(self, baseline: "MetricsSnapshot") -> float:
        """Return % FP reduction compared to a baseline approach."""
        if baseline.false_positive_rate == 0:
            return 0.0
        return (
            (baseline.false_positive_rate - self.false_positive_rate)
            / baseline.false_positive_rate
            * 100
        )

    def summary_row(self) -> dict[str, Any]:
        return {
            "approach": self.approach,
            "split": self.split,
            "n_samples": self.n_samples,
            "macro_f1": round(self.macro_f1, 4),
            "accuracy": round(self.accuracy, 4),
            "macro_precision": round(self.macro_precision, 4),
            "macro_recall": round(self.macro_recall, 4),
            "fpr": round(self.false_positive_rate, 4),
            "fp_count": self.false_positive_count,
            "avg_latency_ms": round(self.avg_latency_ms, 2),
        }


class Prediction(BaseModel):
    """One model prediction for evaluation bookkeeping."""

    sample_id: str
    true_label: str
    predicted_label: str
    confidence: float = 0.0
    latency_ms: float = 0.0
    approach: str = ""


class BenchmarkReport(BaseModel):
    """
    Aggregated comparison of all three approaches on the test set.
    Saved to evaluation/results/ as JSON and CSV.
    """

    title: str = "Semantic Drift Detection — Approach Comparison"
    dataset_path: str = ""
    n_test_samples: int = 0
    severity_labels: list[str] = Field(default_factory=lambda: list(SEVERITY_LABELS))

    approaches: dict[str, MetricsSnapshot] = Field(default_factory=dict)
    predictions: dict[str, list[Prediction]] = Field(default_factory=dict)

    # Research targets
    target_macro_f1: float = 0.87
    target_fp_reduction_pct: float = 30.0

    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def best_approach(self) -> str | None:
        if not self.approaches:
            return None
        return max(self.approaches, key=lambda k: self.approaches[k].macro_f1)

    def target_met(self) -> dict[str, bool]:
        best = self.best_approach()
        if not best:
            return {"macro_f1": False, "fp_reduction": False}
        snap = self.approaches[best]
        baseline = self.approaches.get("rule_based")
        fp_reduction = snap.fp_reduction_vs(baseline) if baseline else 0.0
        return {
            "macro_f1": snap.macro_f1 >= self.target_macro_f1,
            "fp_reduction": fp_reduction >= self.target_fp_reduction_pct,
        }

    def to_markdown_table(self) -> str:
        """Render a markdown comparison table for the dissertation."""
        header = (
            "| Approach | N | Macro F1 | Accuracy | Precision | Recall | FPR | Avg Latency |\n"
            "|----------|---|----------|----------|-----------|--------|-----|-------------|\n"
        )
        rows = []
        for name, snap in self.approaches.items():
            rows.append(
                f"| {name.replace('_', ' ').title()} "
                f"| {snap.n_samples} "
                f"| **{snap.macro_f1:.4f}** "
                f"| {snap.accuracy:.4f} "
                f"| {snap.macro_precision:.4f} "
                f"| {snap.macro_recall:.4f} "
                f"| {snap.false_positive_rate:.4f} "
                f"| {snap.avg_latency_ms:.1f} ms |"
            )
        return header + "\n".join(rows)
