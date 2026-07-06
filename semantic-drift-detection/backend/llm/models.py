"""Pydantic models for LLM analysis outputs."""

from typing import Any

from pydantic import BaseModel, Field, field_validator


class LLMAnalysisResult(BaseModel):
    """
    Structured output from the LLM Reasoning Engine.

    Produced by zero-shot (B) or fine-tuned (C) inference and compared
    against the rule-based baseline (A) in the evaluation framework.
    """

    severity: str = Field(..., description="Critical | High | Medium | Low")
    intentional: bool = Field(
        ..., description="Whether the drift appears deliberate or accidental"
    )
    reasoning: str = Field(..., description="Full semantic explanation of the drift risk")
    impact: list[str] = Field(default_factory=list, description="List of potential impacts")
    remediation_summary: str = Field(..., description="One-line fix recommendation")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Model confidence 0–1")
    # Fine-tuned (grounded) model extras — optional so zero-shot / mock results are unaffected
    risk_score: float = Field(default=0.0, ge=0.0, le=10.0, description="0–10 fine-grained risk score")
    policy_id: str = Field(default="", description="Governing policy id (grounding link)")
    cwe: str = Field(default="", description="CWE id where the model cites one")
    mode: str = Field(default="zero_shot", description="zero_shot | few_shot | fine_tuned")
    raw_response: str = Field(default="", description="Raw model output before parsing")
    tokens_used: int = Field(default=0)
    latency_ms: float = Field(default=0.0)

    @field_validator("severity")
    @classmethod
    def validate_severity(cls, v: str) -> str:
        allowed = {"Critical", "High", "Medium", "Low"}
        normalised = v.strip().capitalize()
        # Handle common model variants
        mapping = {
            "critical": "Critical",
            "high": "High",
            "medium": "Medium",
            "med": "Medium",
            "moderate": "Medium",
            "low": "Low",
            "info": "Low",
            "informational": "Low",
        }
        result = mapping.get(v.strip().lower(), normalised)
        if result not in allowed:
            return "Medium"  # safe default if model hallucinates an unknown label
        return result
