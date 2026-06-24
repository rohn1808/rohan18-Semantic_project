"""
Terraform sandbox validation endpoint.

POST /api/v1/validate/hcl — syntax-check arbitrary HCL in an isolated workspace
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.api.schemas.requests import ValidateHCLRequest
from backend.api.schemas.responses import DiagnosticResponse, SandboxValidationResponse
from backend.utils.logger import get_logger
from backend.validation.sandbox import validate_hcl_patch

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/validate", tags=["Sandbox Validation"])


@router.post(
    "/hcl",
    response_model=SandboxValidationResponse,
    summary="Validate Terraform HCL in an isolated sandbox",
    status_code=status.HTTP_200_OK,
)
async def validate_hcl(body: ValidateHCLRequest) -> SandboxValidationResponse:
    """
    Write the supplied HCL to a temporary workspace and run
    `terraform validate -json` + `terraform fmt -check`.

    Returns structured diagnostics including error/warning messages,
    line numbers, and formatting diff.

    Set `run_init=true` for full provider validation (slower — requires
    network access or locally cached providers).
    """
    try:
        result = await validate_hcl_patch(
            body.hcl,
            run_init=body.run_init,
        )
        logger.info(
            "hcl_validated",
            status=result.status.value,
            errors=result.error_count,
        )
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
    except Exception as exc:
        logger.error("hcl_validation_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"HCL validation failed: {exc}",
        ) from exc
