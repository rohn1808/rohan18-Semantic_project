"""
Metric computation for the evaluation framework.

All functions are pure — they take lists of labels and return dicts,
making them trivially testable without any model or dataset.
"""

from __future__ import annotations

from collections import defaultdict

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from backend.evaluation.models import (
    SEVERITY_LABELS,
    MetricsSnapshot,
    PerClassMetrics,
    Prediction,
)


def compute_metrics(
    predictions: list[Prediction],
    approach: str,
    split: str = "test",
) -> MetricsSnapshot:
    """
    Compute the full metric set from a list of Prediction objects.

    Returns a MetricsSnapshot with macro F1, per-class breakdown,
    FPR, and latency statistics.
    """
    if not predictions:
        return MetricsSnapshot(approach=approach, split=split)

    y_true = [p.true_label for p in predictions]
    y_pred = [p.predicted_label for p in predictions]
    latencies = [p.latency_ms for p in predictions]

    # Clamp unknown labels
    valid = set(SEVERITY_LABELS)
    y_true = [y if y in valid else "Medium" for y in y_true]
    y_pred = [y if y in valid else "Medium" for y in y_pred]

    macro_f1 = f1_score(y_true, y_pred, labels=SEVERITY_LABELS, average="macro", zero_division=0)
    accuracy = accuracy_score(y_true, y_pred)
    macro_precision = precision_score(
        y_true, y_pred, labels=SEVERITY_LABELS, average="macro", zero_division=0
    )
    macro_recall = recall_score(
        y_true, y_pred, labels=SEVERITY_LABELS, average="macro", zero_division=0
    )

    report = classification_report(
        y_true, y_pred, labels=SEVERITY_LABELS, output_dict=True, zero_division=0
    )

    per_class = [
        PerClassMetrics(
            label=label,
            precision=report.get(label, {}).get("precision", 0.0),
            recall=report.get(label, {}).get("recall", 0.0),
            f1=report.get(label, {}).get("f1-score", 0.0),
            support=int(report.get(label, {}).get("support", 0)),
        )
        for label in SEVERITY_LABELS
    ]

    cm = _build_confusion_matrix(y_true, y_pred)
    fp_count, fpr = _false_positive_stats(y_true, y_pred)

    total_latency = sum(latencies)
    avg_latency = total_latency / len(latencies) if latencies else 0.0

    fn_count = sum(1 for t, p in zip(y_true, y_pred) if t != p and t in valid)

    return MetricsSnapshot(
        approach=approach,
        split=split,
        n_samples=len(predictions),
        macro_f1=round(macro_f1, 6),
        accuracy=round(accuracy, 6),
        macro_precision=round(macro_precision, 6),
        macro_recall=round(macro_recall, 6),
        per_class=per_class,
        false_positive_rate=round(fpr, 6),
        false_positive_count=fp_count,
        false_negative_count=fn_count,
        avg_latency_ms=round(avg_latency, 3),
        total_latency_ms=round(total_latency, 3),
        confusion_matrix=cm,
    )


def _build_confusion_matrix(
    y_true: list[str], y_pred: list[str]
) -> dict[str, dict[str, int]]:
    """Build a confusion matrix as a nested dict {true: {pred: count}}."""
    cm: dict[str, dict[str, int]] = {
        label: {l2: 0 for l2 in SEVERITY_LABELS} for label in SEVERITY_LABELS
    }
    for t, p in zip(y_true, y_pred):
        if t in cm and p in cm[t]:
            cm[t][p] += 1
    return cm


def _false_positive_stats(
    y_true: list[str], y_pred: list[str]
) -> tuple[int, float]:
    """
    Compute total false positives and macro-averaged FPR.

    FPR per class = FP / (FP + TN)
    Macro FPR = mean of per-class FPRs
    """
    fp_counts: dict[str, int] = defaultdict(int)
    tn_counts: dict[str, int] = defaultdict(int)

    for t, p in zip(y_true, y_pred):
        for label in SEVERITY_LABELS:
            actual_pos = t == label
            pred_pos = p == label
            if not actual_pos and pred_pos:
                fp_counts[label] += 1
            if not actual_pos and not pred_pos:
                tn_counts[label] += 1

    total_fp = sum(fp_counts.values())
    fprs = []
    for label in SEVERITY_LABELS:
        fp = fp_counts[label]
        tn = tn_counts[label]
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fprs.append(fpr)

    macro_fpr = sum(fprs) / len(fprs) if fprs else 0.0
    return total_fp, macro_fpr


def compare_approaches(snapshots: list[MetricsSnapshot]) -> dict[str, dict]:
    """
    Build a side-by-side comparison dict of multiple MetricsSnapshots.
    Used for the dissertation results table.
    """
    result = {}
    baseline = next((s for s in snapshots if s.approach == "rule_based"), None)

    for snap in snapshots:
        row = snap.summary_row()
        if baseline and snap.approach != "rule_based":
            row["fp_reduction_vs_rule_based_pct"] = round(
                snap.fp_reduction_vs(baseline), 2
            )
        result[snap.approach] = row
    return result
