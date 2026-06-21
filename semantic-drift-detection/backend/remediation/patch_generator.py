"""
Remediation Patch Generator — Phase 6.

Produces a Terraform HCL patch for a given TerraformDriftEvent using:
  1. Template strategy  — deterministic, fast, covers common drift types
  2. LLM strategy       — for novel/unseen drift types (async)
  3. Hybrid strategy    — template scaffold filled with LLM suggestions

The generated patch is validated with python-hcl2 where applicable.

Usage
-----
    from backend.remediation.patch_generator import PatchGenerator
    from backend.drift_detection.models import TerraformDriftEvent

    gen = PatchGenerator()
    patch = await gen.generate(event)
    print(patch.hcl_patch)
"""

from __future__ import annotations

import re
import textwrap
from typing import Any

from backend.drift_detection.models import TerraformDriftEvent
from backend.llm.models import LLMAnalysisResult
from backend.llm.prompts import sanitise
from backend.remediation.models import (
    PatchStrategy,
    RemediationPatch,
    RiskLevel,
    ValidationStatus,
)
from backend.remediation.templates import lookup_template
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── HCL Validator ─────────────────────────────────────────────────────────────

def validate_hcl(hcl: str) -> tuple[ValidationStatus, str | None]:
    """
    Attempt to parse `hcl` with python-hcl2.
    Returns (status, error_message_or_None).
    """
    try:
        import hcl2  # type: ignore[import]
        import io

        hcl2.load(io.StringIO(hcl))
        return ValidationStatus.VALID, None
    except ImportError:
        return ValidationStatus.SKIPPED, "python-hcl2 not installed"
    except Exception as exc:
        return ValidationStatus.INVALID_SYNTAX, str(exc)


# ── Risk escalation ────────────────────────────────────────────────────────────

def _escalate_risk(base: RiskLevel, event: TerraformDriftEvent) -> RiskLevel:
    """Bump risk level when environment is production."""
    prod_envs = {"prod", "production", "prd"}
    if event.environment.lower() in prod_envs:
        order = [RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH, RiskLevel.CRITICAL]
        idx = order.index(base)
        return order[min(idx + 1, len(order) - 1)]
    return base


# ── Apply command builder ──────────────────────────────────────────────────────

def _apply_command(resource: str) -> str:
    return f"terraform plan -target={resource} && terraform apply -target={resource}"


# ── LLM Prompt for patch generation ───────────────────────────────────────────

_LLM_PATCH_SYSTEM = textwrap.dedent("""
    You are a senior DevOps engineer specialising in Terraform Infrastructure-as-Code.
    Your task: generate a minimal, valid Terraform HCL resource block that RESTORES
    a drifted resource back to its intended configuration.

    Rules:
    - Output ONLY valid Terraform HCL inside a ```hcl ... ``` fence.
    - Do not output JSON, YAML, shell commands, or explanations outside the fence.
    - Use placeholder values like <your-value> for secrets or org-specific IDs.
    - Include a lifecycle block only if strictly necessary.
    - The patch must be idempotent (safe to apply multiple times).
""").strip()


def _build_llm_patch_prompt(event: TerraformDriftEvent) -> str:
    return textwrap.dedent(f"""
        A Terraform drift has been detected. Generate a remediation HCL patch.

        Resource type : {sanitise(event.resource_type)}
        Resource name : {sanitise(event.resource.split(".")[-1] if "." in event.resource else event.resource)}
        Field changed : {sanitise(event.field)}
        Before (desired): {sanitise(str(event.before))}
        After  (actual) : {sanitise(str(event.after))}
        Provider      : {event.provider.value}
        Environment   : {sanitise(event.environment)}

        Original HCL:
        ```hcl
        {sanitise(event.original_block)}
        ```

        Drifted HCL:
        ```hcl
        {sanitise(event.drifted_block)}
        ```

        Output only the corrective HCL patch inside a ```hcl fence.
    """).strip()


def _extract_hcl_from_llm(raw: str) -> str | None:
    """Extract the first ```hcl ... ``` code block from a model response."""
    m = re.search(r"```hcl\s*(.*?)```", raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```\s*(resource\s+.*?)```", raw, re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


# ── Fallback patch ─────────────────────────────────────────────────────────────

def _fallback_patch(event: TerraformDriftEvent) -> str:
    resource_name = event.resource.split(".")[-1] if "." in event.resource else event.resource
    return textwrap.dedent(f"""
        # MANUAL REVIEW REQUIRED — no automated template available for this drift type.
        # Drift detected on: {event.resource_type}.{resource_name}
        # Field           : {event.field}
        # Before (desired): {event.before}
        # After  (actual) : {event.after}

        resource "{event.resource_type}" "{resource_name}" {{
          {event.field} = {_hcl_value(event.before)}

          # Verify this change before applying.
        }}
    """).strip()


def _hcl_value(v: Any) -> str:
    """Convert a Python value to an HCL literal."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return f'"{v}"'
    if isinstance(v, list):
        items = ", ".join(_hcl_value(i) for i in v)
        return f"[{items}]"
    if isinstance(v, dict):
        pairs = "\n".join(f'    {k} = {_hcl_value(val)}' for k, val in v.items())
        return f"{{\n{pairs}\n  }}"
    return f'"{v}"'


# ── PatchGenerator ─────────────────────────────────────────────────────────────

class PatchGenerator:
    """
    Generates Terraform HCL remediation patches for drift events.

    Strategies (in priority order):
    1. Template — fast deterministic lookup; covers ~25 common drift types
    2. LLM      — async call to reasoning engine for novel drift types
    3. Fallback — placeholder block with manual-review comment

    Parameters
    ----------
    reasoning_engine : LLMReasoningEngine | None
        If provided, enables LLM-assisted patch generation for drift types
        not covered by templates. Pass None to disable LLM (template-only mode).
    validate : bool
        Whether to run python-hcl2 validation on generated patches.
    """

    def __init__(self, reasoning_engine: Any = None, validate: bool = True) -> None:
        self._engine = reasoning_engine
        self._validate = validate

    # ── Public API ─────────────────────────────────────────────────────────────

    async def generate(
        self,
        event: TerraformDriftEvent,
        analysis: LLMAnalysisResult | None = None,
    ) -> RemediationPatch:
        """Generate a remediation patch for a single drift event."""
        resource_name = (
            event.resource.split(".")[-1] if "." in event.resource else event.resource
        )

        template_fn = lookup_template(event.resource_type, event.field)

        if template_fn:
            hcl, explanation, risk, recreate = template_fn(
                resource_name, event.resource_type, event.field, event.before, event.after
            )
            strategy = PatchStrategy.TEMPLATE
            logger.info("patch_template_hit", resource=event.resource, field=event.field)
        elif self._engine is not None:
            hcl, explanation, risk, recreate, strategy = await self._llm_patch(
                event, analysis, resource_name
            )
        else:
            hcl = _fallback_patch(event)
            explanation = (
                "No template matched this drift type and no LLM engine is configured. "
                "Manual review required before applying."
            )
            risk = RiskLevel.HIGH
            recreate = False
            strategy = PatchStrategy.TEMPLATE

        risk = _escalate_risk(risk, event)

        val_status, val_error = (
            validate_hcl(hcl) if self._validate else (ValidationStatus.SKIPPED, None)
        )

        # If HCL is invalid syntax, append a notice
        if val_status == ValidationStatus.INVALID_SYNTAX:
            logger.warning(
                "patch_hcl_invalid", resource=event.resource, error=val_error
            )
            hcl = f"# SYNTAX WARNING: {val_error}\n\n{hcl}"

        patch = RemediationPatch(
            drift_event_id=event.id,
            resource=event.resource,
            resource_type=event.resource_type,
            field=event.field,
            before_value=event.before,
            after_value=event.after,
            hcl_patch=hcl,
            explanation=explanation,
            risk_level=risk,
            strategy=strategy,
            validation_status=val_status,
            validation_error=val_error,
            apply_command=_apply_command(event.resource),
            requires_recreation=recreate,
            tags=list(event.resource_type.split("_")[:2]),
        )
        logger.info(
            "patch_generated",
            resource=event.resource,
            strategy=strategy.value,
            risk=risk.value,
            validation=val_status.value,
        )
        return patch

    async def generate_batch(
        self,
        events: list[TerraformDriftEvent],
        analyses: list[LLMAnalysisResult] | None = None,
    ) -> list[RemediationPatch]:
        """Generate patches for a list of drift events."""
        import asyncio

        analyses = analyses or [None] * len(events)  # type: ignore[list-item]
        tasks = [self.generate(ev, an) for ev, an in zip(events, analyses)]
        return await asyncio.gather(*tasks)

    # ── LLM strategy ──────────────────────────────────────────────────────────

    async def _llm_patch(
        self,
        event: TerraformDriftEvent,
        analysis: LLMAnalysisResult | None,
        resource_name: str,
    ) -> tuple[str, str, RiskLevel, bool, PatchStrategy]:
        """Call the LLM to generate an HCL patch for an unrecognised drift type."""
        prompt = _build_llm_patch_prompt(event)
        messages = [
            {"role": "system", "content": _LLM_PATCH_SYSTEM},
            {"role": "user", "content": prompt},
        ]

        try:
            raw = await self._engine._generate_with_retry(messages)
            hcl = _extract_hcl_from_llm(raw)
            if not hcl:
                raise ValueError("LLM did not return an HCL block")

            explanation = (
                analysis.remediation_summary
                if analysis and analysis.remediation_summary
                else f"LLM-generated patch for drift on '{resource_name}.{event.field}'."
            )

            # Infer risk from analysis severity if available
            risk = _severity_to_risk(analysis.severity if analysis else "Medium")
            logger.info("patch_llm_success", resource=event.resource)
            return hcl, explanation, risk, False, PatchStrategy.LLM

        except Exception as exc:
            logger.warning("patch_llm_failed", resource=event.resource, error=str(exc))
            hcl = _fallback_patch(event)
            return (
                hcl,
                "LLM patch generation failed; manual review required.",
                RiskLevel.HIGH,
                False,
                PatchStrategy.TEMPLATE,
            )


def _severity_to_risk(severity: str) -> RiskLevel:
    mapping = {
        "Critical": RiskLevel.CRITICAL,
        "High": RiskLevel.HIGH,
        "Medium": RiskLevel.MEDIUM,
        "Low": RiskLevel.LOW,
    }
    return mapping.get(severity, RiskLevel.MEDIUM)
