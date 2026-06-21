"""
LLM Reasoning Engine — Approaches B (zero-shot / few-shot) and C (fine-tuned).

Wraps any HuggingFace causal-LM or chat-completion API behind a unified
async interface. Supports three inference modes:

  zero_shot   — direct prompting, no examples (Approach B baseline)
  few_shot    — 5 curated examples prepended (Approach B enhanced)
  fine_tuned  — loads a LoRA adapter on top of the base model (Approach C)

The engine is designed to be model-agnostic: swap the backend by changing
LLM_MODEL_NAME and LLM_ADAPTER_PATH in .env with no code changes.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Literal

from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backend.drift_detection.models import TerraformDriftEvent
from backend.llm.models import LLMAnalysisResult
from backend.llm.prompts import (
    build_context_prompt,
    build_messages,
    build_task_prompt,
)
from backend.utils.logger import get_logger

logger = get_logger(__name__)

InferenceMode = Literal["zero_shot", "few_shot", "fine_tuned"]

# ── JSON extraction ───────────────────────────────────────────────────────────

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BARE_JSON_RE = re.compile(r"\{[^{}]*\"severity\"[^{}]*\}", re.DOTALL)


def _extract_json(text: str) -> dict[str, Any]:
    """
    Pull a JSON object out of potentially messy model output.

    Tries, in order:
      1. Direct json.loads (clean output)
      2. Code-fenced JSON block
      3. Regex for bare JSON object containing "severity"
    """
    text = text.strip()

    # 1. Direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2. Fenced block
    m = _JSON_BLOCK_RE.search(text)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass

    # 3. Bare JSON grep
    m = _BARE_JSON_RE.search(text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass

    raise ValueError(f"No valid JSON found in model output: {text[:300]!r}")


def _parse_result(raw: str, mode: InferenceMode, latency_ms: float) -> LLMAnalysisResult:
    """Convert raw model text into a validated LLMAnalysisResult."""
    try:
        data = _extract_json(raw)
    except ValueError:
        logger.warning("json_extraction_failed", raw_preview=raw[:200])
        # Graceful degradation — return a low-confidence Medium result
        return LLMAnalysisResult(
            severity="Medium",
            intentional=False,
            reasoning=f"LLM output could not be parsed. Raw: {raw[:200]}",
            impact=["Unable to determine impact — manual review required"],
            remediation_summary="Review drift manually; LLM parsing failed.",
            confidence=0.10,
            mode=mode,
            raw_response=raw,
            latency_ms=latency_ms,
        )

    return LLMAnalysisResult(
        severity=data.get("severity", "Medium"),
        intentional=bool(data.get("intentional", False)),
        reasoning=str(data.get("reasoning", "")),
        impact=list(data.get("impact", [])),
        remediation_summary=str(data.get("remediation_summary", "")),
        confidence=float(data.get("confidence", 0.5)),
        mode=mode,
        raw_response=raw,
        latency_ms=latency_ms,
    )


# ── Token budget guard ────────────────────────────────────────────────────────

def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English/HCL text."""
    return len(text) // 4


def _trim_to_budget(messages: list[dict[str, str]], max_tokens: int) -> list[dict[str, str]]:
    """
    Drop few-shot examples from the middle of the message list if the
    total prompt would exceed the token budget.  System and final user
    messages are always preserved.
    """
    total = sum(_estimate_tokens(m["content"]) for m in messages)
    if total <= max_tokens:
        return messages

    # Keep system (index 0) and final user message (index -1)
    system = messages[0]
    final = messages[-1]
    middle = messages[1:-1]

    # Drop few-shot pairs from the end of the middle block until within budget
    while middle and total > max_tokens:
        removed = middle.pop()
        total -= _estimate_tokens(removed["content"])
        if middle:
            removed = middle.pop()
            total -= _estimate_tokens(removed["content"])

    result = [system] + middle + [final]
    logger.info("token_budget_trimmed", original_msgs=len(messages), kept=len(result))
    return result


# ── Backend adapters ──────────────────────────────────────────────────────────

class _HFBackend:
    """
    HuggingFace Transformers inference backend.
    Loaded lazily on first use to avoid importing torch at module load time.
    """

    def __init__(
        self,
        model_name: str,
        adapter_path: str | None,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        self._model_name = model_name
        self._adapter_path = adapter_path
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._pipeline: Any = None

    def _load(self) -> None:
        if self._pipeline is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        logger.info("loading_model", model=self._model_name)
        tokenizer = AutoTokenizer.from_pretrained(self._model_name)

        model_kwargs: dict[str, Any] = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "device_map": "auto",
            "trust_remote_code": False,
        }

        model = AutoModelForCausalLM.from_pretrained(self._model_name, **model_kwargs)

        if self._adapter_path:
            from peft import PeftModel
            logger.info("loading_lora_adapter", adapter=self._adapter_path)
            model = PeftModel.from_pretrained(model, self._adapter_path)

        self._pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self._max_new_tokens,
            temperature=self._temperature,
            do_sample=self._temperature > 0,
            return_full_text=False,
        )
        logger.info("model_loaded", model=self._model_name)

    def generate(self, messages: list[dict[str, str]]) -> str:
        self._load()
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        # Apply chat template if available (Mistral/Llama-3 instruction format)
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            # Fallback: concatenate roles manually
            prompt = "\n".join(
                f"<{m['role'].upper()}>{m['content']}</{m['role'].upper()}>"
                for m in messages
            )

        outputs = self._pipeline(prompt)
        return outputs[0]["generated_text"].strip()


class _MockBackend:
    """
    Deterministic mock backend for unit tests.
    Returns configurable JSON without loading any model.
    """

    def __init__(self, response: str) -> None:
        self._response = response

    def generate(self, messages: list[dict[str, str]]) -> str:
        return self._response


# ── LLMReasoningEngine ────────────────────────────────────────────────────────

class LLMReasoningEngine:
    """
    Async reasoning engine supporting zero-shot, few-shot, and fine-tuned modes.

    Usage
    -----
    engine = LLMReasoningEngine(mode="zero_shot", model_name="mistralai/Mistral-7B-Instruct-v0.2")
    result = await engine.analyse(drift_event)
    """

    def __init__(
        self,
        mode: InferenceMode = "zero_shot",
        model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        adapter_path: str | None = None,
        max_tokens: int = 4096,
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        max_retries: int = 3,
        _backend: Any = None,  # injected in tests
    ) -> None:
        self.mode = mode
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        if _backend is not None:
            self._backend = _backend
        else:
            self._backend = _HFBackend(
                model_name=model_name,
                adapter_path=adapter_path,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )

        logger.info(
            "llm_engine_initialised",
            mode=mode,
            model=model_name,
            adapter=adapter_path,
        )

    async def analyse(self, event: TerraformDriftEvent) -> LLMAnalysisResult:
        """Analyse a single drift event and return a structured result."""
        context = build_context_prompt(
            resource=event.resource,
            resource_type=event.resource_type,
            field=event.field,
            before=event.before,
            after=event.after,
            provider=event.provider.value,
            environment=event.environment,
            original_block=event.original_block,
            drifted_block=event.drifted_block,
        )
        context += f"\n\n{build_task_prompt()}"
        messages = build_messages(context, mode=self.mode)
        messages = _trim_to_budget(messages, self.max_tokens)

        t_start = time.monotonic()
        raw = await self._generate_with_retry(messages)
        latency_ms = (time.monotonic() - t_start) * 1000

        result = _parse_result(raw, self.mode, latency_ms)
        logger.info(
            "llm_analysis_complete",
            resource=event.resource,
            mode=self.mode,
            severity=result.severity,
            confidence=result.confidence,
            latency_ms=round(latency_ms, 1),
        )
        return result

    async def analyse_batch(
        self, events: list[TerraformDriftEvent]
    ) -> list[LLMAnalysisResult]:
        """Analyse multiple drift events sequentially (use asyncio.gather for concurrency)."""
        results = []
        for event in events:
            result = await self.analyse(event)
            results.append(result)
        return results

    async def _generate_with_retry(self, messages: list[dict[str, str]]) -> str:
        """Call the backend with exponential-backoff retry on transient errors."""
        last_exc: Exception | None = None

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(self.max_retries),
                wait=wait_exponential(multiplier=1, min=1, max=10),
                retry=retry_if_exception_type((RuntimeError, TimeoutError, OSError)),
                reraise=True,
            ):
                with attempt:
                    try:
                        return self._backend.generate(messages)
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        last_exc = exc
                        logger.warning(
                            "llm_generation_retry",
                            attempt=attempt.retry_state.attempt_number,
                            error=str(exc),
                        )
                        raise
        except (RuntimeError, TimeoutError, OSError, RetryError) as exc:
            last_exc = exc

        # All retries exhausted — return graceful fallback
        logger.error("llm_generation_failed", error=str(last_exc))
        return json.dumps(
            {
                "severity": "Medium",
                "intentional": False,
                "reasoning": f"LLM inference failed after {self.max_retries} retries: {last_exc}",
                "impact": ["Unable to assess — inference failure"],
                "remediation_summary": "Manual review required.",
                "confidence": 0.05,
            }
        )
