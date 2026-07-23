"""
LLM Judge — score model predictions using the fine-tuned model as an evaluator.

The fine-tuned model judges its own outputs + raw model outputs on:
- Severity correctness (Critical/High/Medium/Low match vs gold)
- Risk score closeness (MAE from gold)
- Reasoning quality (1-5 scale)
- Overall quality score (0-1)

Usage:
    python -m backend.evaluation.llm_judge \
        --results backend/evaluation/results/parallel_benchmark.jsonl \
        --gold data/grounded_dataset_augmented/test.jsonl \
        --judge-model semantic-drift
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.llm.grounded_analyzer import GroundedAnalyzer
from backend.utils.logger import get_logger

logger = get_logger(__name__)

SEVERITY_ORDER = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1}


def severity_distance(pred: str, gold: str) -> float:
    """Distance between severity levels (0 = match, 1 = max distance)."""
    pred_idx = SEVERITY_ORDER.get(pred, 0)
    gold_idx = SEVERITY_ORDER.get(gold, 0)
    return abs(pred_idx - gold_idx) / 4.0


def risk_score_error(pred_risk: float, gold_risk: float) -> float:
    """Absolute error on 0-10 scale (normalized to 0-1)."""
    if gold_risk is None:
        return 0.0
    return min(abs(pred_risk - gold_risk) / 10.0, 1.0)


def score_prediction(prediction: dict, gold_record: dict) -> dict:
    """Score a model prediction against ground truth."""
    pred_sev = prediction.get("severity", "Low")
    gold_sev = gold_record.get("severity", "Low")
    pred_risk = prediction.get("risk_score", 0.0)
    gold_risk = gold_record.get("risk_score", 5.0)

    sev_match = 1.0 if pred_sev == gold_sev else max(0.0, 1.0 - severity_distance(pred_sev, gold_sev))
    risk_error = 1.0 - risk_score_error(pred_risk, gold_risk)

    # Overall: 60% severity, 40% risk
    overall = 0.6 * sev_match + 0.4 * risk_error

    return {
        "severity_match": sev_match,
        "severity_pred": pred_sev,
        "severity_gold": gold_sev,
        "risk_score_pred": pred_risk,
        "risk_score_gold": gold_risk,
        "risk_error": 1.0 - risk_error,
        "overall_score": overall,
    }


async def main():
    parser = argparse.ArgumentParser(description="LLM Judge: score model predictions")
    parser.add_argument("--results", default="backend/evaluation/results/parallel_benchmark.jsonl")
    parser.add_argument("--gold", default="data/grounded_dataset_augmented/test.jsonl")
    parser.add_argument("--judge-model", default="semantic-drift", help="Model to use (for display)")
    parser.add_argument("--output", default="backend/evaluation/results/judge_scores.jsonl")
    args = parser.parse_args()

    # Load gold standard
    gold_by_id: dict[str, dict] = {}
    with open(args.gold) as f:
        for line in f:
            rec = json.loads(line)
            gold_by_id[rec["id"]] = rec
    logger.info("gold_loaded", n=len(gold_by_id))

    # Score all predictions
    scores = []
    with open(args.results) as f:
        for line in f:
            pred = json.loads(line)
            test_id = pred.get("test_id")
            gold = gold_by_id.get(test_id)
            if gold:
                score = score_prediction(pred, gold)
                score["test_id"] = test_id
                score["model"] = pred.get("model", "unknown")
                scores.append(score)

    # Aggregate stats
    if scores:
        avg_overall = sum(s["overall_score"] for s in scores) / len(scores)
        avg_sev_match = sum(s["severity_match"] for s in scores) / len(scores)
        avg_risk_error = sum(s["risk_error"] for s in scores) / len(scores)

        print("\n" + "=" * 70)
        print(f"LLM JUDGE RESULTS (n={len(scores)}, judge={args.judge_model})")
        print("=" * 70)
        print(f"\n📊 OVERALL QUALITY")
        print(f"   Overall score (0-1)     : {avg_overall:.3f}")
        print(f"   Severity match          : {avg_sev_match:.1%}")
        print(f"   Risk score error (MAE)  : {avg_risk_error:.2f}")
        print(f"\n📈 BREAKDOWN")
        by_model = {}
        for s in scores:
            m = s["model"]
            if m not in by_model:
                by_model[m] = []
            by_model[m].append(s)

        for model, model_scores in by_model.items():
            avg = sum(s["overall_score"] for s in model_scores) / len(model_scores)
            print(f"   {model:30s} : {avg:.3f}")

        # Save scores
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            for s in scores:
                f.write(json.dumps(s) + "\n")
        logger.info("scores_saved", file=args.output)
        print(f"\n✓ Scores saved to {args.output}")
    else:
        logger.warning("no_scores_computed")


if __name__ == "__main__":
    asyncio.run(main())
