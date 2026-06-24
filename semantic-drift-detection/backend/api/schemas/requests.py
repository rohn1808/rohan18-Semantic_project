"""API request schemas — validated input models for all endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class DetectFromTextRequest(BaseModel):
    """Detect drift by comparing HCL config text against state text."""

    hcl_config: str = Field(
        ...,
        description="Terraform .tf configuration as a string",
        min_length=10,
    )
    hcl_state: str | None = Field(
        default=None,
        description="terraform.tfstate JSON as a string (optional)",
    )
    provider: str = Field(default="aws", description="Cloud provider: aws | azurerm | google")
    environment: str = Field(default="dev", description="Deployment environment")
    run_llm: bool = Field(
        default=False,
        description="If true, run LLM analysis on each detected drift event",
    )

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        allowed = {"aws", "azurerm", "google", "unknown"}
        v = v.lower()
        if v not in allowed:
            raise ValueError(f"provider must be one of {allowed}")
        return v


class DetectFromPlanRequest(BaseModel):
    """Detect drift from a `terraform plan -json` NDJSON output."""

    plan_json: str = Field(
        ...,
        description="Output of `terraform plan -json` (NDJSON format)",
        min_length=10,
    )
    environment: str = Field(default="dev")
    run_llm: bool = Field(default=False)


class DriftEventRequest(BaseModel):
    """A single drift event for analysis or remediation."""

    id: str = Field(default="drift-api-0001")
    resource: str = Field(..., description="Fully-qualified resource address, e.g. aws_s3_bucket.logs")
    resource_type: str = Field(..., description="Terraform resource type")
    field: str = Field(..., description="Attribute that drifted")
    before: Any = Field(..., description="Desired (config) value")
    after: Any = Field(..., description="Actual (live) value")
    change_type: str = Field(default="configuration")
    provider: str = Field(default="aws")
    environment: str = Field(default="dev")
    original_block: str = Field(default="")
    drifted_block: str = Field(default="")

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, v: str) -> str:
        v = v.lower()
        if v not in {"aws", "azurerm", "google", "unknown"}:
            return "unknown"
        return v


class AnalyseBatchRequest(BaseModel):
    events: list[DriftEventRequest] = Field(..., min_length=1, max_length=50)


class RemediateBatchRequest(BaseModel):
    events: list[DriftEventRequest] = Field(..., min_length=1, max_length=50)


class ValidateHCLRequest(BaseModel):
    hcl: str = Field(..., description="Terraform HCL to validate", min_length=5)
    run_init: bool = Field(
        default=False,
        description="Run terraform init before validate (slower but more accurate)",
    )
