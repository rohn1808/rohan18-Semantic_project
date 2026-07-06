"""
Evaluator — runs a single approach against a JSONL test dataset.

Each approach (A / B / C) maps to a prediction strategy:
  rule_based  — RuleEngine.top_result() → severity label
  zero_shot   — LLMReasoningEngine(mode="zero_shot") → severity
  fine_tuned  — LLMReasoningEngine(mode="fine_tuned") → severity

The Evaluator is stateless beyond its injected engine; all state
(predictions, metrics) is returned as Pydantic objects.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.drift_detection.rule_engine import RuleEngine
from backend.evaluation.metrics import compute_metrics
from backend.evaluation.models import MetricsSnapshot, Prediction
from backend.llm.reasoning_engine import LLMReasoningEngine
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_test_dataset(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load JSONL evaluation dataset, optionally capping at `limit` samples."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
            if limit and len(records) >= limit:
                break

    logger.info("dataset_loaded", path=str(path), n=len(records))
    return records


def _scenario_to_event(record: dict[str, Any]) -> TerraformDriftEvent:
    """Convert a DriftScenario JSONL record into a TerraformDriftEvent."""
    provider_map = {"aws": Provider.AWS, "azurerm": Provider.AZURE, "google": Provider.GCP}
    provider = provider_map.get(record.get("provider", "aws").lower(), Provider.UNKNOWN)

    return TerraformDriftEvent(
        id=record.get("id", f"eval-{uuid.uuid4().hex[:8]}"),
        resource=f"{record.get('resource_type','unknown')}.{record.get('resource_name','resource')}",
        resource_type=record.get("resource_type", "unknown"),
        field=record.get("field_changed", "unknown"),
        before=record.get("before_value", ""),
        after=record.get("after_value", ""),
        change_type=ChangeType.CONFIGURATION,
        provider=provider,
        environment=record.get("environment", "dev"),
        original_block=record.get("original_config", ""),
        drifted_block=record.get("drifted_config", ""),
    )


# ── Rule-based predictor ──────────────────────────────────────────────────────

class RuleBasedPredictor:
    """Approach A: deterministic rule engine severity prediction."""

    def __init__(self, rule_engine: RuleEngine | None = None) -> None:
        self._engine = rule_engine or RuleEngine()

    def predict(self, event: TerraformDriftEvent) -> tuple[str, float]:
        t = time.monotonic()
        top = self._engine.top_result(event)
        latency = (time.monotonic() - t) * 1000
        severity = top.severity.value if top and top.matched else "Medium"
        confidence = top.confidence if top and top.matched else 0.5
        return severity, confidence, latency

    def predict_batch(
        self, events: list[TerraformDriftEvent]
    ) -> list[tuple[str, float, float]]:
        return [self.predict(e) for e in events]


# ── LLM-based predictor ───────────────────────────────────────────────────────

class LLMPredictor:
    """Approach B (zero-shot) or C (fine-tuned): async LLM severity prediction."""

    def __init__(self, engine: LLMReasoningEngine) -> None:
        self._engine = engine

    async def predict(self, event: TerraformDriftEvent) -> tuple[str, float, float]:
        t = time.monotonic()
        result = await self._engine.analyse(event)
        latency = (time.monotonic() - t) * 1000
        return result.severity, result.confidence, latency

    async def predict_batch(
        self, events: list[TerraformDriftEvent]
    ) -> list[tuple[str, float, float]]:
        tasks = [self.predict(e) for e in events]
        return await asyncio.gather(*tasks)


# ── Evaluator ─────────────────────────────────────────────────────────────────

class Evaluator:
    """
    Runs one approach against a JSONL dataset and returns predictions
    and aggregate metrics.

    Parameters
    ----------
    approach : str
        "rule_based" | "zero_shot" | "fine_tuned"
    rule_engine : RuleEngine | None
        Required when approach == "rule_based"
    llm_engine : LLMReasoningEngine | None
        Required when approach in ("zero_shot", "fine_tuned")
    """

    def __init__(
        self,
        approach: str,
        rule_engine: RuleEngine | None = None,
        llm_engine: LLMReasoningEngine | None = None,
    ) -> None:
        if approach not in ("rule_based", "zero_shot", "fine_tuned"):
            raise ValueError(f"Unknown approach: {approach!r}")
        self.approach = approach
        self._rule_predictor = RuleBasedPredictor(rule_engine) if approach == "rule_based" else None
        self._llm_predictor = LLMPredictor(llm_engine) if llm_engine else None

    async def evaluate(
        self,
        dataset_path: str | Path,
        split: str = "test",
        limit: int | None = None,
    ) -> tuple[list[Prediction], MetricsSnapshot]:
        """
        Load dataset, run predictions, compute and return metrics.
        """
        records = load_test_dataset(dataset_path, limit=limit)
        events = [_scenario_to_event(r) for r in records]
        true_labels = [r.get("severity", "Medium") for r in records]
        sample_ids = [r.get("id", f"sample-{i}") for i, r in enumerate(records)]

        logger.info(
            "evaluation_start",
            approach=self.approach,
            n=len(events),
            split=split,
        )

        # Run predictions
        if self.approach == "rule_based":
            raw = self._rule_predictor.predict_batch(events)   # type: ignore[union-attr]
        else:
            if self._llm_predictor is None:
                raise RuntimeError("LLM engine required for approach: " + self.approach)
            raw = await self._llm_predictor.predict_batch(events)

        # Build Prediction objects
        predictions = [
            Prediction(
                sample_id=sample_ids[i],
                true_label=true_labels[i],
                predicted_label=pred[0],
                confidence=pred[1],
                latency_ms=pred[2],
                approach=self.approach,
            )
            for i, pred in enumerate(raw)
        ]

        metrics = compute_metrics(predictions, approach=self.approach, split=split)
        logger.info(
            "evaluation_complete",
            approach=self.approach,
            macro_f1=metrics.macro_f1,
            accuracy=metrics.accuracy,
            fpr=metrics.false_positive_rate,
        )
        return predictions, metrics
