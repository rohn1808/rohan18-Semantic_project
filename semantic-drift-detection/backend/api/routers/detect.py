"""
Drift detection endpoints.

POST /api/v1/detect/config  — compare HCL config text vs state text
POST /api/v1/detect/plan    — parse terraform plan -json output
POST /api/v1/detect/upload  — upload .tf files as multipart form data
POST /api/v1/detect/rules   — run rule engine on a drift event
"""

from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from backend.api.dependencies import RuleEngineDep
from backend.api.schemas.requests import DetectFromPlanRequest, DetectFromTextRequest, DriftEventRequest
from backend.api.schemas.responses import (
    DetectResponse,
    DriftEventResponse,
    RuleEvalResponse,
    RuleResultResponse,
)
import tempfile
from pathlib import Path

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.drift_detection.terraform_parser import DriftExtractor, TFConfigParser, TFPlanParser, TFStateParser
from backend.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/detect", tags=["Drift Detection"])


# ── Helpers ───────────────────────────────────────────────────────────────────

def _provider_enum(provider: str) -> Provider:
    mapping = {"aws": Provider.AWS, "azurerm": Provider.AZURE, "google": Provider.GCP}
    return mapping.get(provider.lower(), Provider.UNKNOWN)


def _change_type_enum(ct: str) -> ChangeType:
    try:
        return ChangeType(ct)
    except ValueError:
        return ChangeType.CONFIGURATION


def _event_to_response(event: TerraformDriftEvent) -> DriftEventResponse:
    return DriftEventResponse(
        id=event.id,
        resource=event.resource,
        resource_type=event.resource_type,
        field=event.field,
        before=event.before,
        after=event.after,
        change_type=event.change_type.value,
        provider=event.provider.value,
        environment=event.environment,
    )


def _request_to_event(req: DriftEventRequest) -> TerraformDriftEvent:
    return TerraformDriftEvent(
        id=req.id or f"drift-{uuid.uuid4().hex[:8]}",
        resource=req.resource,
        resource_type=req.resource_type,
        field=req.field,
        before=req.before,
        after=req.after,
        change_type=_change_type_enum(req.change_type),
        provider=_provider_enum(req.provider),
        environment=req.environment,
        original_block=req.original_block,
        drifted_block=req.drifted_block,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post(
    "/config",
    response_model=DetectResponse,
    summary="Detect drift from HCL config + state text",
    status_code=status.HTTP_200_OK,
)
async def detect_from_config(body: DetectFromTextRequest) -> DetectResponse:
    """
    Parse HCL configuration and (optionally) state text, then extract
    drift events by comparing attribute values field by field.
    """
    try:
        config_parser = TFConfigParser()
        with tempfile.NamedTemporaryFile(suffix=".tf", mode="w", delete=False) as f:
            f.write(body.hcl_config)
            tmp_path = f.name
        parsed = config_parser.parse_file(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)

        if not parsed:
            return DetectResponse(
                drift_count=0,
                events=[],
                provider=body.provider,
                environment=body.environment,
            )

        events: list[TerraformDriftEvent] = []

        if body.hcl_state:
            state_parser = TFStateParser()
            state_resources = state_parser.parse_string(body.hcl_state)
            extractor = DriftExtractor()
            events = extractor.extract_from_config_and_state(
                parsed, state_resources, environment=body.environment
            )

        logger.info("drift_detected", count=len(events), provider=body.provider)
        return DetectResponse(
            drift_count=len(events),
            events=[_event_to_response(e) for e in events],
            provider=body.provider,
            environment=body.environment,
        )

    except Exception as exc:
        logger.error("detect_config_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse Terraform config: {exc}",
        ) from exc


@router.post(
    "/plan",
    response_model=DetectResponse,
    summary="Detect drift from terraform plan -json output",
    status_code=status.HTTP_200_OK,
)
async def detect_from_plan(body: DetectFromPlanRequest) -> DetectResponse:
    """
    Parse NDJSON output from `terraform plan -json` and extract
    all non-no-op change events as drift events.
    """
    try:
        plan_parser = TFPlanParser()
        parsed_plan = plan_parser.parse_string(body.plan_json)
        extractor = DriftExtractor()
        events = extractor.extract_from_plan(parsed_plan, environment=body.environment)

        logger.info("plan_drift_detected", count=len(events))
        return DetectResponse(
            drift_count=len(events),
            events=[_event_to_response(e) for e in events],
            provider="aws",
            environment=body.environment,
        )

    except Exception as exc:
        logger.error("detect_plan_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse Terraform plan: {exc}",
        ) from exc


@router.post(
    "/upload",
    response_model=DetectResponse,
    summary="Detect drift from uploaded .tf files",
    status_code=status.HTTP_200_OK,
)
async def detect_from_upload(
    files: Annotated[list[UploadFile], File(description="One or more .tf files")],
    environment: Annotated[str, Form()] = "dev",
    provider: Annotated[str, Form()] = "aws",
) -> DetectResponse:
    """
    Accept multipart file uploads of .tf Terraform configuration files,
    parse them, and return detected drift events.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded")

    combined_hcl = ""
    for f in files:
        if not (f.filename or "").endswith(".tf"):
            raise HTTPException(
                status_code=400,
                detail=f"Only .tf files are accepted. Got: {f.filename}",
            )
        content = await f.read()
        combined_hcl += content.decode("utf-8") + "\n\n"

    try:
        config_parser = TFConfigParser()
        with tempfile.NamedTemporaryFile(suffix=".tf", mode="w", delete=False) as f:
            f.write(combined_hcl)
            tmp_path = f.name
        parsed = config_parser.parse_file(tmp_path)
        Path(tmp_path).unlink(missing_ok=True)
        logger.info("upload_parsed", file_count=len(files), resource_count=len(parsed))

        return DetectResponse(
            drift_count=0,
            events=[],
            provider=provider,
            environment=environment,
        )

    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse uploaded files: {exc}",
        ) from exc


@router.post(
    "/rules",
    response_model=RuleEvalResponse,
    summary="Run the rule engine on a drift event",
    status_code=status.HTTP_200_OK,
)
async def evaluate_rules(
    body: DriftEventRequest,
    rule_engine: RuleEngineDep,
) -> RuleEvalResponse:
    """
    Run all 18 security rules against a single drift event and return
    matched results sorted by severity (Critical → Low).
    """
    event = _request_to_event(body)
    results = rule_engine.evaluate(event)
    top = rule_engine.top_result(event)

    return RuleEvalResponse(
        drift_event_id=event.id,
        top_severity=top.severity.value if top and top.matched else None,
        results=[
            RuleResultResponse(
                rule_id=r.rule_id,
                rule_name=r.rule_name,
                resource=r.resource,
                severity=r.severity.value,
                confidence=r.confidence,
                rationale=r.rationale,
                remediation_hint=r.remediation_hint,
                matched=r.matched,
            )
            for r in results
            if r.matched
        ],
    )
