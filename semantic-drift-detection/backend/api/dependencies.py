"""
FastAPI dependency injection — shared engine instances.

All heavyweight objects (LLMReasoningEngine, PatchGenerator, ValidationRunner)
are created once at startup and injected via Depends() so every request
shares the same instance without reloading model weights.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from backend.drift_detection.rule_engine import RuleEngine
from backend.llm.reasoning_engine import LLMReasoningEngine
from backend.remediation.patch_generator import PatchGenerator
from backend.utils.config import settings
from backend.utils.logger import get_logger
from backend.validation.runner import ValidationRunner

logger = get_logger(__name__)


# ── Rule Engine ───────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_rule_engine() -> RuleEngine:
    logger.info("initialising_rule_engine")
    return RuleEngine()


def get_rule_engine() -> RuleEngine:
    return _get_rule_engine()


# ── LLM Reasoning Engine ──────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_llm_engine() -> LLMReasoningEngine:
    mode = settings.llm_mode
    model = settings.llm_model_name
    logger.info("initialising_llm_engine", mode=mode, model=model)

    # Use mock backend unless a real mode is explicitly configured
    if mode in ("mock", "") or not mode:
        return LLMReasoningEngine(mode="mock")

    adapter_path = settings.llm_adapter_path if mode == "fine_tuned" else None
    return LLMReasoningEngine(
        mode=mode,
        model_name=model,
        adapter_path=adapter_path,
    )


def get_llm_engine() -> LLMReasoningEngine:
    return _get_llm_engine()


# ── Patch Generator ───────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_patch_generator() -> PatchGenerator:
    logger.info("initialising_patch_generator")
    engine = _get_llm_engine()
    return PatchGenerator(reasoning_engine=engine, validate=True)


def get_patch_generator() -> PatchGenerator:
    return _get_patch_generator()


# ── Validation Runner ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_validation_runner() -> ValidationRunner:
    logger.info("initialising_validation_runner")
    return ValidationRunner(
        patch_generator=_get_patch_generator(),
        sandbox_timeout=settings.sandbox_timeout_seconds,
        run_init=False,
    )


def get_validation_runner() -> ValidationRunner:
    return _get_validation_runner()


# ── Typed aliases (convenience) ───────────────────────────────────────────────

RuleEngineDep = Annotated[RuleEngine, Depends(get_rule_engine)]
LLMEngineDep = Annotated[LLMReasoningEngine, Depends(get_llm_engine)]
PatchGeneratorDep = Annotated[PatchGenerator, Depends(get_patch_generator)]
ValidationRunnerDep = Annotated[ValidationRunner, Depends(get_validation_runner)]
