"""
/api/v1/evaluate  — evaluation and benchmarking endpoints.

POST /api/v1/evaluate/metrics        — compute metrics from predictions payload
POST /api/v1/evaluate/benchmark      — run rule-based + optional LLM benchmark
GET  /api/v1/evaluate/report         — return the last saved benchmark report
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.api.dependencies import LLMEngineDep, RuleEngineDep
from backend.evaluation.benchmark import RESULTS_DIR, BenchmarkRunner, load_report
from backend.evaluation.metrics import compute_metrics, compare_approaches
from backend.evaluation.models import BenchmarkReport, MetricsSnapshot, Prediction
from backend.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/api/v1/evaluate", tags=["evaluate"])

DATASET_PATH = Path("data/synthetic_dataset/test.jsonl")


# ── Request / Response models ─────────────────────────────────────────────────

class PredictionItem(BaseModel):
    sample_id: str
    true_label: str
    predicted_label: str
    confidence: float = 0.0
    latency_ms: float = 0.0


class MetricsRequest(BaseModel):
    approach: str
    split: str = "test"
    predictions: list[PredictionItem] = Field(min_length=1)


class MetricsResponse(BaseModel):
    approach: str
    split: str
    n_samples: int
    macro_f1: float
    accuracy: float
    macro_precision: float
    macro_recall: float
    false_positive_rate: float
    false_positive_count: int
    avg_latency_ms: float


class BenchmarkRequest(BaseModel):
    dataset_path: str = "data/synthetic_dataset/test.jsonl"
    limit: int | None = Field(None, ge=1, le=5000)
    run_zero_shot: bool = False
    run_fine_tuned: bool = False


class BenchmarkResponse(BaseModel):
    best_approach: str | None
    n_test_samples: int
    target_macro_f1: float
    target_fp_reduction_pct: float
    targets_met: dict[str, bool]
    approaches: dict[str, MetricsResponse]
    markdown_table: str


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/metrics", response_model=MetricsResponse, summary="Compute metrics from predictions")
async def compute_from_predictions(body: MetricsRequest) -> MetricsResponse:
    """
    Compute macro F1, per-class breakdown, and FPR from a list of
    (true_label, predicted_label) pairs — no dataset file needed.
    """
    preds = [
        Prediction(
            sample_id=p.sample_id,
            true_label=p.true_label,
            predicted_label=p.predicted_label,
            confidence=p.confidence,
            latency_ms=p.latency_ms,
            approach=body.approach,
        )
        for p in body.predictions
    ]
    snap = compute_metrics(preds, approach=body.approach, split=body.split)
    return MetricsResponse(
        approach=snap.approach,
        split=snap.split,
        n_samples=snap.n_samples,
        macro_f1=snap.macro_f1,
        accuracy=snap.accuracy,
        macro_precision=snap.macro_precision,
        macro_recall=snap.macro_recall,
        false_positive_rate=snap.false_positive_rate,
        false_positive_count=snap.false_positive_count,
        avg_latency_ms=snap.avg_latency_ms,
    )


@router.post("/benchmark", response_model=BenchmarkResponse, summary="Run A/B/C benchmark")
async def run_benchmark(
    body: BenchmarkRequest,
    rule_engine: RuleEngineDep,
    llm_engine: LLMEngineDep,
) -> BenchmarkResponse:
    """
    Run the full benchmark comparison: Approach A (rule-based) always runs.
    Approach B (zero-shot) and C (fine-tuned) run only when requested via flags.

    The dataset must already exist on disk.
    """
    dataset = Path(body.dataset_path)
    if not dataset.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Dataset not found: {body.dataset_path}. Generate it with 'make dataset'.",
        )

    runner = BenchmarkRunner(
        dataset_path=dataset,
        rule_engine=rule_engine,
        zero_shot_engine=llm_engine if body.run_zero_shot else None,
        fine_tuned_engine=None,   # fine-tuned requires adapter on disk; CLI only
        limit=body.limit,
    )

    try:
        report = await runner.run_and_save()
    except Exception as exc:
        logger.error("benchmark_failed", error=str(exc))
        raise HTTPException(status_code=500, detail=f"Benchmark failed: {exc}") from exc

    def _to_response(snap: MetricsSnapshot) -> MetricsResponse:
        return MetricsResponse(
            approach=snap.approach,
            split=snap.split,
            n_samples=snap.n_samples,
            macro_f1=snap.macro_f1,
            accuracy=snap.accuracy,
            macro_precision=snap.macro_precision,
            macro_recall=snap.macro_recall,
            false_positive_rate=snap.false_positive_rate,
            false_positive_count=snap.false_positive_count,
            avg_latency_ms=snap.avg_latency_ms,
        )

    return BenchmarkResponse(
        best_approach=report.best_approach(),
        n_test_samples=report.n_test_samples,
        target_macro_f1=report.target_macro_f1,
        target_fp_reduction_pct=report.target_fp_reduction_pct,
        targets_met=report.target_met(),
        approaches={k: _to_response(v) for k, v in report.approaches.items()},
        markdown_table=report.to_markdown_table(),
    )


@router.get("/report", response_model=BenchmarkResponse, summary="Return last saved benchmark")
async def get_last_report() -> BenchmarkResponse:
    """Return the most recently saved benchmark report from disk."""
    json_path = RESULTS_DIR / "benchmark_report.json"
    if not json_path.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark report found. Run POST /api/v1/evaluate/benchmark first.",
        )

    try:
        report = load_report(json_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to load report: {exc}") from exc

    def _to_response(snap: MetricsSnapshot) -> MetricsResponse:
        return MetricsResponse(
            approach=snap.approach,
            split=snap.split,
            n_samples=snap.n_samples,
            macro_f1=snap.macro_f1,
            accuracy=snap.accuracy,
            macro_precision=snap.macro_precision,
            macro_recall=snap.macro_recall,
            false_positive_rate=snap.false_positive_rate,
            false_positive_count=snap.false_positive_count,
            avg_latency_ms=snap.avg_latency_ms,
        )

    return BenchmarkResponse(
        best_approach=report.best_approach(),
        n_test_samples=report.n_test_samples,
        target_macro_f1=report.target_macro_f1,
        target_fp_reduction_pct=report.target_fp_reduction_pct,
        targets_met=report.target_met(),
        approaches={k: _to_response(v) for k, v in report.approaches.items()},
        markdown_table=report.to_markdown_table(),
    )
