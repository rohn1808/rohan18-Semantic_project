"""
Remediation endpoints.

POST /api/v1/remediate         — generate HCL patch for a drift event
POST /api/v1/remediate/validate — generate patch + sandbox validate
POST /api/v1/remediate/batch   — generate patches for multiple events
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, status

from backend.api.dependencies import PatchGeneratorDep, ValidationRunnerDep
from backend.api.schemas.requests import DriftEventRequest, RemediateBatchRequest
from backend.api.schemas.responses import (
    DiagnosticResponse,
    RemediationBatchResponse,
    RemediationResponse,
    SandboxValidationResponse,
)
from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.remediation.models import RemediationPatch
from backend.utils.logger import get_logger
from backend.validation.models import SandboxValidationResult
from backend.validation.runner import ValidatedPatch

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/remediate", tags=["Remediation"])


# ── Converters ────────────────────────────────────────────────────────────────

def _to_event(req: DriftEventRequest) -> TerraformDriftEvent:
    def _p(p: str) -> Provider:
        return {"aws": Provider.AWS, "azurerm": Provider.AZURE, "google": Provider.GCP}.get(
            p.lower(), Provider.UNKNOWN
        )

    def _ct(ct: str) -> ChangeType:
        try:
            return ChangeType(ct)
        except ValueError:
            return ChangeType.CONFIGURATION

    return TerraformDriftEvent(
        id=req.id or f"drift-{uuid.uuid4().hex[:8]}",
        resource=req.resource,
        resource_type=req.resource_type,
        field=req.field,
        before=req.before,
        after=req.after,
        change_type=_ct(req.change_type),
        provider=_p(req.provider),
        environment=req.environment,
        original_block=req.original_block,
        drifted_block=req.drifted_block,
    )


def _patch_to_response(patch: RemediationPatch) -> RemediationResponse:
    return RemediationResponse(
        drift_event_id=patch.drift_event_id,
        resource=patch.resource,
        field=patch.field,
        hcl_patch=patch.hcl_patch,
        explanation=patch.explanation,
        risk_level=patch.risk_level.value,
        strategy=patch.strategy.value,
        validation_status=patch.validation_status.value,
        requires_recreation=patch.requires_recreation,
        apply_command=patch.apply_command,
        estimated_downtime=patch.estimated_downtime,
        tags=patch.tags,
    )


def _sandbox_to_response(result: SandboxValidationResult) -> SandboxValidationResponse:
    return SandboxValidationResponse(
        status=result.status.value,
        is_valid=result.is_valid,
        error_count=result.error_count,
        warning_count=result.warning_count,
        fmt_issues=result.fmt_issues,
        fmt_diff=result.fmt_diff,
        diagnostics=[
            DiagnosticResponse(
                severity=d.severity.value,
                summary=d.summary,
                detail=d.detail,
                filename=d.filename,
                line=d.line,
            )
            for d in result.diagnostics
        ],
        terraform_version=result.terraform_version,
        total_elapsed_ms=result.total_elapsed_ms,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post(
    "",
    response_model=RemediationResponse,
    summary="Generate a Terraform HCL remediation patch",
    status_code=status.HTTP_200_OK,
)
async def generate_patch(
    body: DriftEventRequest,
    generator: PatchGeneratorDep,
) -> RemediationResponse:
    """
    Generate a Terraform HCL patch that restores a drifted resource
    to its intended configuration. Uses template lookup first, then
    LLM-assisted generation for novel drift types.
    """
    try:
        event = _to_event(body)
        patch = await generator.generate(event)
        logger.info(
            "patch_generated", resource=event.resource,
            strategy=patch.strategy.value, risk=patch.risk_level.value,
        )
        return _patch_to_response(patch)
    except Exception as exc:
        logger.error("remediate_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Patch generation failed: {exc}",
        ) from exc


@router.post(
    "/validate",
    summary="Generate patch and validate it in the Terraform sandbox",
    status_code=status.HTTP_200_OK,
)
async def generate_and_validate(
    body: DriftEventRequest,
    runner: ValidationRunnerDep,
) -> dict:
    """
    Generate a remediation patch then validate its HCL syntax using
    `terraform validate -json` in an isolated temp workspace.
    """
    try:
        event = _to_event(body)
        validated: ValidatedPatch = await runner.validate_event(event)
        return {
            "patch": _patch_to_response(validated.patch),
            "sandbox": _sandbox_to_response(validated.sandbox_result),
            "is_safe_to_apply": validated.is_safe_to_apply,
            "report": validated.report(),
        }
    except Exception as exc:
        logger.error("remediate_validate_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Validated patch generation failed: {exc}",
        ) from exc


@router.post(
    "/batch",
    response_model=RemediationBatchResponse,
    summary="Generate patches for multiple drift events",
    status_code=status.HTTP_200_OK,
)
async def generate_batch(
    body: RemediateBatchRequest,
    generator: PatchGeneratorDep,
) -> RemediationBatchResponse:
    """
    Generate HCL remediation patches for up to 50 drift events
    concurrently using asyncio.gather.
    """
    try:
        events = [_to_event(req) for req in body.events]
        patches = await generator.generate_batch(events)
        return RemediationBatchResponse(
            count=len(patches),
            patches=[_patch_to_response(p) for p in patches],
        )
    except Exception as exc:
        logger.error("remediate_batch_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch patch generation failed: {exc}",
        ) from exc
