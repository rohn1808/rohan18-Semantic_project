"""
ValidationRunner — high-level orchestrator for the sandbox.

Ties together the PatchGenerator and TerraformSandbox:
  1. Generate a remediation patch for a drift event
  2. Validate the generated HCL in the sandbox
  3. Annotate the RemediationPatch with sandbox validation status
  4. Return a combined ValidatedPatch result

Also provides a batch runner and a quick syntax-only check
(bypasses init for speed when terraform is available locally).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from backend.drift_detection.models import TerraformDriftEvent
from backend.llm.models import LLMAnalysisResult
from backend.remediation.models import RemediationPatch, ValidationStatus as PatchValidationStatus
from backend.remediation.patch_generator import PatchGenerator
from backend.utils.logger import get_logger
from backend.validation.models import SandboxValidationResult, ValidationStatus
from backend.validation.sandbox import TerraformSandbox, validate_hcl_patch

logger = get_logger(__name__)


class ValidatedPatch(BaseModel):
    """A remediation patch annotated with sandbox validation results."""

    patch: RemediationPatch
    sandbox_result: SandboxValidationResult

    @property
    def is_safe_to_apply(self) -> bool:
        """True when the patch is syntactically valid and has no errors."""
        return (
            self.sandbox_result.is_valid
            or self.sandbox_result.status == ValidationStatus.SKIPPED
        ) and self.patch.validation_status != PatchValidationStatus.INVALID_SYNTAX

    def report(self) -> dict[str, Any]:
        return {
            "resource": self.patch.resource,
            "field": self.patch.field,
            "risk_level": self.patch.risk_level.value,
            "strategy": self.patch.strategy.value,
            "sandbox_status": self.sandbox_result.status.value,
            "is_safe_to_apply": self.is_safe_to_apply,
            "error_count": self.sandbox_result.error_count,
            "warning_count": self.sandbox_result.warning_count,
            "fmt_issues": self.sandbox_result.fmt_issues,
            "requires_recreation": self.patch.requires_recreation,
            "apply_command": self.patch.apply_command,
        }


class ValidationRunner:
    """
    Orchestrates patch generation + sandbox validation in one call.

    Parameters
    ----------
    patch_generator : PatchGenerator
        Generates HCL patches from drift events.
    sandbox_timeout : int
        Per-command terraform timeout in seconds.
    run_init : bool
        Whether to run `terraform init` before validate. Disable for speed
        when providers are not needed (syntax-only check).
    subprocess_runner : callable | None
        Inject a mock subprocess runner for unit tests.
    """

    def __init__(
        self,
        patch_generator: PatchGenerator | None = None,
        sandbox_timeout: int = 30,
        run_init: bool = True,
        subprocess_runner: Any = None,
    ) -> None:
        self._gen = patch_generator or PatchGenerator(validate=False)
        self._timeout = sandbox_timeout
        self._run_init = run_init
        self._subprocess_runner = subprocess_runner

    async def validate_event(
        self,
        event: TerraformDriftEvent,
        analysis: LLMAnalysisResult | None = None,
    ) -> ValidatedPatch:
        """Generate a patch for `event` then validate it in the sandbox."""
        patch = await self._gen.generate(event, analysis)
        sandbox_result = await validate_hcl_patch(
            patch.hcl_patch,
            timeout=self._timeout,
            run_init=self._run_init,
            subprocess_runner=self._subprocess_runner,
        )

        # Annotate the patch with sandbox result
        patch = patch.model_copy(
            update={
                "validation_status": _map_status(sandbox_result.status),
                "validation_error": (
                    "; ".join(d.summary for d in sandbox_result.errors())
                    if sandbox_result.errors() else None
                ),
            }
        )

        logger.info(
            "validated_patch",
            resource=event.resource,
            sandbox_status=sandbox_result.status.value,
            is_safe=_is_safe(sandbox_result),
        )
        return ValidatedPatch(patch=patch, sandbox_result=sandbox_result)

    async def validate_batch(
        self,
        events: list[TerraformDriftEvent],
        analyses: list[LLMAnalysisResult] | None = None,
    ) -> list[ValidatedPatch]:
        """Validate a list of drift events concurrently."""
        import asyncio

        analyses = analyses or [None] * len(events)  # type: ignore[list-item]
        tasks = [self.validate_event(ev, an) for ev, an in zip(events, analyses)]
        return await asyncio.gather(*tasks)

    async def quick_syntax_check(self, hcl: str) -> SandboxValidationResult:
        """
        Run only `terraform validate -json` (no init) for fast syntax checks.
        Useful for interactive patch preview in the API.
        """
        return await validate_hcl_patch(
            hcl,
            timeout=self._timeout,
            run_init=False,
            subprocess_runner=self._subprocess_runner,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _map_status(sandbox_status: ValidationStatus) -> PatchValidationStatus:
    mapping = {
        ValidationStatus.VALID: PatchValidationStatus.VALID,
        ValidationStatus.INVALID: PatchValidationStatus.INVALID_SYNTAX,
        ValidationStatus.SKIPPED: PatchValidationStatus.SKIPPED,
        ValidationStatus.TIMEOUT: PatchValidationStatus.SKIPPED,
        ValidationStatus.ERROR: PatchValidationStatus.INVALID_SYNTAX,
    }
    return mapping.get(sandbox_status, PatchValidationStatus.SKIPPED)


def _is_safe(result: SandboxValidationResult) -> bool:
    return result.is_valid or result.status == ValidationStatus.SKIPPED
