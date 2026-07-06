"""API response schemas — serialised output models for all endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Drift Detection ───────────────────────────────────────────────────────────

class DriftEventResponse(BaseModel):
    id: str
    resource: str
    resource_type: str
    field: str
    before: Any
    after: Any
    change_type: str
    provider: str
    environment: str
    severity_hint: str | None = None    # from rule engine top result


class DetectResponse(BaseModel):
    drift_count: int
    events: list[DriftEventResponse]
    provider: str
    environment: str
    detected_at: datetime = Field(default_factory=datetime.utcnow)


# ── LLM Analysis ──────────────────────────────────────────────────────────────

class AnalysisResponse(BaseModel):
    drift_event_id: str
    severity: str
    risk_score: float = 0.0          # 0–10 fine-grained score (fine-tuned model)
    intentional: bool
    reasoning: str
    impact: list[str]
    remediation_summary: str
    policy_id: str = ""              # governing policy the model cites (grounding)
    cwe: str = ""
    confidence: float
    mode: str
    latency_ms: float


class AnalysisBatchResponse(BaseModel):
    count: int
    results: list[AnalysisResponse]


# ── Rule Engine ───────────────────────────────────────────────────────────────

class RuleResultResponse(BaseModel):
    rule_id: str
    rule_name: str
    resource: str
    severity: str
    confidence: float
    rationale: str
    remediation_hint: str
    matched: bool


class RuleEvalResponse(BaseModel):
    drift_event_id: str
    results: list[RuleResultResponse]
    top_severity: str | None = None


# ── Remediation ───────────────────────────────────────────────────────────────

class RemediationResponse(BaseModel):
    drift_event_id: str
    resource: str
    field: str
    hcl_patch: str
    explanation: str
    risk_level: str
    strategy: str
    validation_status: str
    requires_recreation: bool
    apply_command: str
    estimated_downtime: str
    tags: list[str]


class RemediationBatchResponse(BaseModel):
    count: int
    patches: list[RemediationResponse]


# ── Sandbox Validation ────────────────────────────────────────────────────────

class DiagnosticResponse(BaseModel):
    severity: str
    summary: str
    detail: str
    filename: str | None
    line: int | None


class SandboxValidationResponse(BaseModel):
    status: str
    is_valid: bool
    error_count: int
    warning_count: int
    fmt_issues: bool
    fmt_diff: str
    diagnostics: list[DiagnosticResponse]
    terraform_version: str
    total_elapsed_ms: float


# ── Full Pipeline ─────────────────────────────────────────────────────────────

class PipelineResponse(BaseModel):
    """Combined detect → analyse → remediate → validate result for one event."""

    event: DriftEventResponse
    analysis: AnalysisResponse | None = None
    rule_results: list[RuleResultResponse] = Field(default_factory=list)
    patch: RemediationResponse | None = None
    sandbox: SandboxValidationResponse | None = None


class FullPipelineResponse(BaseModel):
    drift_count: int
    results: list[PipelineResponse]
    environment: str
    provider: str
    processed_at: datetime = Field(default_factory=datetime.utcnow)


# ── System Info ───────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    service: str
    version: str = "0.1.0"


class InfoResponse(BaseModel):
    service: str
    version: str
    llm_mode: str
    llm_model: str
    debug: bool
    environment: str
    phases_complete: list[str]
