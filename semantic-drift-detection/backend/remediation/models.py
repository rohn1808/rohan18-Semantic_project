"""Pydantic models for the Remediation Patch Generator."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class PatchStrategy(str, Enum):
    TEMPLATE = "template"   # deterministic rule-based HCL template
    LLM = "llm"             # LLM-generated patch
    HYBRID = "hybrid"       # template structure filled with LLM suggestions


class ValidationStatus(str, Enum):
    VALID = "valid"
    INVALID_SYNTAX = "invalid_syntax"
    SKIPPED = "skipped"         # python-hcl2 unavailable or not applicable
    PARTIAL = "partial"         # parse succeeded but incomplete block


class RiskLevel(str, Enum):
    LOW = "low"           # adds a resource or tag, no deletion
    MEDIUM = "medium"     # modifies an existing attribute
    HIGH = "high"         # removes access, changes encryption, affects traffic
    CRITICAL = "critical" # destructive — requires manual review before apply


class RemediationPatch(BaseModel):
    """A generated Terraform HCL patch that resolves a detected drift event."""

    drift_event_id: str
    resource: str
    resource_type: str
    field: str
    before_value: Any
    after_value: Any

    hcl_patch: str = Field(description="The complete HCL block(s) to apply")
    explanation: str = Field(description="Human-readable description of what the patch does")
    risk_level: RiskLevel
    strategy: PatchStrategy
    validation_status: ValidationStatus = ValidationStatus.SKIPPED
    validation_error: str | None = None

    apply_command: str = Field(
        default="terraform apply -target=<resource>",
        description="Suggested terraform apply command",
    )
    estimated_downtime: str = Field(
        default="none",
        description="Expected downtime window if applied",
    )
    requires_recreation: bool = Field(
        default=False,
        description="True if the change forces resource replacement",
    )
    tags: list[str] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("hcl_patch")
    @classmethod
    def patch_must_not_be_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("hcl_patch must not be empty")
        return v.strip()

    def summary(self) -> dict[str, Any]:
        return {
            "drift_event_id": self.drift_event_id,
            "resource": self.resource,
            "field": self.field,
            "strategy": self.strategy.value,
            "risk_level": self.risk_level.value,
            "validation_status": self.validation_status.value,
            "requires_recreation": self.requires_recreation,
        }
