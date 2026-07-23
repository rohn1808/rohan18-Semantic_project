"""
Approach A evaluation — rule-based baseline on the grounded test set.

The rule engine expects field-level drift events, but the grounded dataset stores
whole-config before/after blocks. This module recovers the changed attribute(s)
by diffing the two HCL blocks, feeds each to the RuleEngine, and takes the
engine's strongest match (giving the baseline its best shot). Cases where no rule
fires are labelled "Low" — a rule scanner that has no matching rule raises no
finding.

It reports macro-F1 / accuracy / per-class plus the rule **coverage rate**: the
fraction of unseen-policy cases the fixed rule set can even reach. That coverage
number is the honest story of the rule-based baseline.

Usage
-----
    python -m backend.evaluation.approach_a --dataset data/grounded_dataset_augmented/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.drift_detection.rule_engine import RuleEngine
from backend.evaluation.metrics import compute_metrics
from backend.evaluation.models import MetricsSnapshot, Prediction
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_ATTR = re.compile(r'^\s*([a-zA-Z0-9_]+)\s*=\s*(.+?)\s*$', re.MULTILINE)
_SEV_RANK = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}
_PROV = {"aws": Provider.AWS, "azurerm": Provider.AZURE, "google": Provider.GCP}


def _coerce(v: str) -> Any:
    v = v.strip().strip('"')
    low = v.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    return v


def diff_attributes(before: str, after: str) -> list[tuple[str, Any, Any]]:
    """Recover changed `key = value` attributes between two HCL blocks."""
    b = dict(_ATTR.findall(before or ""))
    a = dict(_ATTR.findall(after or ""))
    changed: list[tuple[str, Any, Any]] = []
    for k, av in a.items():
        if k not in b:
            changed.append((k, None, _coerce(av)))
        elif b[k].strip() != av.strip():
            changed.append((k, _coerce(b[k]), _coerce(av)))
    for k, bv in b.items():
        if k not in a:
            changed.append((k, _coerce(bv), None))
    return changed


def _events_for(record: dict) -> list[TerraformDriftEvent]:
    attrs = diff_attributes(record.get("before_config", ""), record.get("after_config", ""))
    if not attrs:
        attrs = [(record.get("field", ""), record.get("before"), record.get("after"))]
    prov = _PROV.get(record.get("provider", "aws"), Provider.AWS)
    rt = record.get("resource_type", "unknown")
    return [
        TerraformDriftEvent(
            id=record.get("id", "a"), resource=f"{rt}.this", resource_type=rt,
            field=fieldname or "", before=before, after=after,
            change_type=ChangeType.CONFIGURATION, provider=prov,
            environment=record.get("environment", "prod"),
            original_block=record.get("before_config", ""),
            drifted_block=record.get("after_config", ""),
        )
        for fieldname, before, after in attrs
    ]


def predict(record: dict, engine: RuleEngine) -> tuple[str, bool, float]:
    """Return (severity, rule_fired, latency_ms). Best match across changed attributes."""
    t0 = time.monotonic()
    best = None
    for ev in _events_for(record):
        top = engine.top_result(ev)
        if top and (best is None or _SEV_RANK[top.severity.value] > _SEV_RANK[best.severity.value]):
            best = top
    latency = (time.monotonic() - t0) * 1000
    if best is not None:
        return best.severity.value, True, latency
    return "Low", False, latency  # no rule fired → no finding


def evaluate(dataset_path: str | Path, engine: RuleEngine | None = None) -> tuple[MetricsSnapshot, float]:
    engine = engine or RuleEngine()
    rows = [json.loads(l) for l in Path(dataset_path).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds: list[Prediction] = []
    fired = 0
    for i, r in enumerate(rows):
        sev, hit, lat = predict(r, engine)
        fired += hit
        preds.append(Prediction(
            sample_id=str(i), true_label=r["severity"], predicted_label=sev,
            confidence=1.0 if hit else 0.3, latency_ms=lat, approach="rule_based",
        ))
    metrics = compute_metrics(preds, approach="rule_based", split="test")
    coverage = fired / len(rows) if rows else 0.0
    logger.info("approach_a_done", n=len(rows), coverage=round(coverage, 3), macro_f1=metrics.macro_f1)
    return metrics, coverage


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Approach A (rule-based) evaluation on the grounded test set")
    parser.add_argument("--dataset", default="data/grounded_dataset_augmented/test.jsonl")
    parser.add_argument("--compare", default="backend/evaluation/results/local_bc_compare.json",
                        help="Existing B/C results file to merge the A row into")
    args = parser.parse_args(argv)

    metrics, coverage = evaluate(args.dataset)
    row = {
        "model": "rule_engine", "n": metrics.n_samples,
        "macro_f1": round(metrics.macro_f1, 3), "accuracy": round(metrics.accuracy, 3),
        "macro_precision": round(metrics.macro_precision, 3), "macro_recall": round(metrics.macro_recall, 3),
        "risk_mae": None,
        "per_class_f1": {pc.label: round(pc.f1, 3) for pc in metrics.per_class},
        "rule_coverage": round(coverage, 3),
    }

    print("\n" + "=" * 60)
    print("  APPROACH A — Rule-based baseline (grounded test set)")
    print("=" * 60)
    print(f"  Samples        : {metrics.n_samples}")
    print(f"  Rule coverage  : {coverage*100:.1f}%  (fraction of cases any rule fired on)")
    print(f"  Macro-F1       : {metrics.macro_f1:.3f}")
    print(f"  Accuracy       : {metrics.accuracy:.3f}")
    print(f"  Per-class F1   : {row['per_class_f1']}")

    # Merge into the A/B/C comparison file if present
    cmp_path = Path(args.compare)
    if cmp_path.exists():
        data = json.loads(cmp_path.read_text(encoding="utf-8"))
        data = {"A_rule_based": row, **data}
        cmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"\n  Merged A row into {cmp_path}")
        print("\n  === A / B / C (macro-F1) ===")
        for key in ("A_rule_based", "B_zeroshot_base", "C_finetuned"):
            if key in data:
                print(f"    {key:<18} macro-F1={data[key]['macro_f1']}  acc={data[key]['accuracy']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
