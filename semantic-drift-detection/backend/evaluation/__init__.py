"""Phase 9: Evaluation Framework — metrics, benchmarking, A/B/C comparison."""

from backend.evaluation.models import (
    BenchmarkReport,
    MetricsSnapshot,
    PerClassMetrics,
    Prediction,
    SEVERITY_LABELS,
)
from backend.evaluation.metrics import compute_metrics, compare_approaches
from backend.evaluation.evaluator import Evaluator, load_test_dataset
from backend.evaluation.benchmark import BenchmarkRunner, save_report, load_report

__all__ = [
    "BenchmarkReport",
    "BenchmarkRunner",
    "Evaluator",
    "MetricsSnapshot",
    "PerClassMetrics",
    "Prediction",
    "SEVERITY_LABELS",
    "compare_approaches",
    "compute_metrics",
    "load_report",
    "load_test_dataset",
    "save_report",
]
