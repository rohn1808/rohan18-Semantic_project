"""
GroundedAnalyzer — Approach C in production.

Runs the fine-tuned drift model locally via Ollama, using the *exact* prompt
format the model was trained on (imported from the dataset builder so the two
can never drift apart). It is a drop-in replacement for LLMReasoningEngine in
the API: it exposes async ``analyse(event)`` and ``analyse_batch(events)`` and
returns an ``LLMAnalysisResult`` — now including the 0–10 ``risk_score`` and the
governing policy grounding the model was trained to produce.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from backend.datasets.grounded_builder import SYSTEM_PROMPT, _user_prompt
from backend.drift_detection.models import TerraformDriftEvent
from backend.evaluation.ollama_eval import ollama_chat
from backend.llm.models import LLMAnalysisResult
from backend.llm.reasoning_engine import _extract_json
from backend.utils.logger import get_logger

logger = get_logger(__name__)

ChatFn = Callable[[str, list[dict], str, float], str]


def _safe_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _config_block(block: str, resource_type: str, field: str, value: Any) -> str:
    """Prefer the raw HCL block; otherwise synthesise a minimal one from the field diff."""
    if block and block.strip():
        return block
    return f'resource "{resource_type}" "this" {{\n  {field} = {value!r}\n}}'


class GroundedAnalyzer:
    """Ollama-backed analyzer for the fine-tuned model (deployment path for Approach C)."""

    def __init__(
        self,
        model: str = "semantic-drift",
        host: str = "http://localhost:11434",
        temperature: float = 0.1,
        chat_fn: ChatFn | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.temperature = temperature
        self._chat_fn = chat_fn or ollama_chat
        logger.info("grounded_analyzer_initialised", model=model, host=host)

    # ── prompt (matches training format exactly) ─────────────────────────────────

    def _messages(self, event: TerraformDriftEvent) -> list[dict[str, str]]:
        before = _config_block(event.original_block, event.resource_type, event.field, event.before)
        after = _config_block(event.drifted_block, event.resource_type, event.field, event.after)
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(event.resource_type, before, after)},
        ]

    # ── inference ────────────────────────────────────────────────────────────────

    async def analyse(self, event: TerraformDriftEvent) -> LLMAnalysisResult:
        messages = self._messages(event)
        t0 = time.monotonic()
        try:
            raw = await asyncio.to_thread(
                self._chat_fn, self.model, messages, self.host, self.temperature
            )
        except Exception as exc:  # noqa: BLE001 — one bad call must degrade gracefully
            logger.warning("grounded_call_failed", resource=event.resource, error=str(exc))
            raw = ""
        latency_ms = (time.monotonic() - t0) * 1000
        result = self._parse(raw, latency_ms)
        logger.info(
            "grounded_analysis_complete",
            resource=event.resource, severity=result.severity, risk=result.risk_score,
        )
        return result

    async def analyse_batch(self, events: list[TerraformDriftEvent]) -> list[LLMAnalysisResult]:
        # Sequential on purpose — concurrent 3B inference OOMs on small/local hardware.
        return [await self.analyse(e) for e in events]

    async def _generate_with_retry(self, messages: list[dict[str, str]]) -> str:
        """
        Raw text generation for callers that build their own prompt (e.g. the
        PatchGenerator). Mirrors LLMReasoningEngine's interface so GroundedAnalyzer
        is a true drop-in replacement.
        """
        try:
            return await asyncio.to_thread(
                self._chat_fn, self.model, messages, self.host, self.temperature
            )
        except Exception as exc:  # noqa: BLE001 — caller handles empty output
            logger.warning("grounded_generate_failed", error=str(exc))
            return ""

    # ── parsing ──────────────────────────────────────────────────────────────────

    def _parse(self, raw: str, latency_ms: float) -> LLMAnalysisResult:
        try:
            data = _extract_json(raw)
        except ValueError:
            logger.warning("grounded_parse_failed", preview=raw[:160])
            return LLMAnalysisResult(
                severity="Medium",
                intentional=False,
                reasoning="Model output could not be parsed; manual review required.",
                impact=["Unable to determine impact — parsing failed"],
                remediation_summary="Manual review required.",
                confidence=0.1,
                risk_score=0.0,
                mode="fine_tuned",
                raw_response=raw,
                latency_ms=latency_ms,
            )
        return LLMAnalysisResult(
            severity=str(data.get("severity", "Medium")),
            intentional=bool(data.get("intentional", False)),
            reasoning=str(data.get("reasoning", "")),
            impact=list(data.get("impact", []) or []),
            remediation_summary=str(data.get("remediation_summary", "")),
            confidence=_clamp(_safe_float(data.get("confidence"), 0.9), 0.0, 1.0),
            risk_score=_clamp(_safe_float(data.get("risk_score"), 0.0), 0.0, 10.0),
            policy_id=str(data.get("policy_id", "")),
            cwe=str(data.get("cwe", "")),
            mode="fine_tuned",
            raw_response=raw,
            latency_ms=latency_ms,
        )
