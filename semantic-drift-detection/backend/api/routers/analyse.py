"""
LLM analysis endpoints.

POST /api/v1/analyse       — analyse a single drift event with the LLM
POST /api/v1/analyse/batch — analyse up to 50 events concurrently
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, status

from backend.api.dependencies import LLMEngineDep
from backend.api.schemas.requests import AnalyseBatchRequest, DriftEventRequest
from backend.api.schemas.responses import AnalysisBatchResponse, AnalysisResponse
from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/analyse", tags=["LLM Analysis"])


def _to_event(req: DriftEventRequest) -> TerraformDriftEvent:
    def _provider(p: str) -> Provider:
        return {"aws": Provider.AWS, "azurerm": Provider.AZURE, "google": Provider.GCP}.get(
            p.lower(), Provider.UNKNOWN
        )

    def _change_type(ct: str) -> ChangeType:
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
        change_type=_change_type(req.change_type),
        provider=_provider(req.provider),
        environment=req.environment,
        original_block=req.original_block,
        drifted_block=req.drifted_block,
    )


def _to_response(event_id: str, result: object) -> AnalysisResponse:
    return AnalysisResponse(
        drift_event_id=event_id,
        severity=result.severity,          # type: ignore[attr-defined]
        risk_score=getattr(result, "risk_score", 0.0),
        intentional=result.intentional,    # type: ignore[attr-defined]
        reasoning=result.reasoning,        # type: ignore[attr-defined]
        impact=result.impact,              # type: ignore[attr-defined]
        remediation_summary=result.remediation_summary,  # type: ignore[attr-defined]
        policy_id=getattr(result, "policy_id", ""),
        cwe=getattr(result, "cwe", ""),
        confidence=result.confidence,      # type: ignore[attr-defined]
        mode=result.mode,                  # type: ignore[attr-defined]
        latency_ms=result.latency_ms,      # type: ignore[attr-defined]
    )


@router.post(
    "",
    response_model=AnalysisResponse,
    summary="Analyse a drift event with the LLM",
    status_code=status.HTTP_200_OK,
)
async def analyse_event(
    body: DriftEventRequest,
    engine: LLMEngineDep,
) -> AnalysisResponse:
    """
    Run the configured LLM (zero-shot, few-shot, or fine-tuned) on a
    single drift event and return severity, intent, reasoning, and impact.
    """
    try:
        event = _to_event(body)
        result = await engine.analyse(event)
        logger.info("analysis_complete", resource=event.resource, severity=result.severity)
        return _to_response(event.id, result)
    except Exception as exc:
        logger.error("analysis_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM analysis failed: {exc}",
        ) from exc


@router.post(
    "/batch",
    response_model=AnalysisBatchResponse,
    summary="Analyse multiple drift events concurrently",
    status_code=status.HTTP_200_OK,
)
async def analyse_batch(
    body: AnalyseBatchRequest,
    engine: LLMEngineDep,
) -> AnalysisBatchResponse:
    """
    Analyse up to 50 drift events concurrently using the LLM engine.
    Results are returned in the same order as the input events.
    """
    try:
        events = [_to_event(req) for req in body.events]
        results = await engine.analyse_batch(events)
        responses = [_to_response(ev.id, res) for ev, res in zip(events, results)]
        return AnalysisBatchResponse(count=len(responses), results=responses)
    except Exception as exc:
        logger.error("batch_analysis_error", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch LLM analysis failed: {exc}",
        ) from exc
