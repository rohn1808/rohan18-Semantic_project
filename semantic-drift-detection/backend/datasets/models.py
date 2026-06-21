"""Pydantic models for synthetic dataset records."""

from pydantic import BaseModel, Field


class DriftScenario(BaseModel):
    """A single labeled Terraform drift scenario for training / evaluation."""

    id: str = Field(..., description="Unique scenario identifier e.g. drift_0001")
    provider: str = Field(..., description="aws | azure | gcp")
    resource_type: str = Field(..., description="Terraform resource type")
    resource_name: str = Field(..., description="Terraform resource name")
    drift_type: str = Field(..., description="Semantic category of the drift")
    field_changed: str = Field(..., description="Attribute that drifted")
    original_config: str = Field(..., description="HCL of declared configuration")
    drifted_config: str = Field(..., description="HCL of live (drifted) configuration")
    severity: str = Field(..., description="Critical | High | Medium | Low")
    explanation: str = Field(..., description="Human-readable explanation of risk")
    remediation_patch: str = Field(..., description="Terraform HCL fix")
    before_value: str = Field(default="", description="Attribute value before drift")
    after_value: str = Field(default="", description="Attribute value after drift")
    environment: str = Field(default="prod", description="prod | staging | dev")
    intentional: bool = Field(default=False, description="Was the drift intentional?")
    tags: list[str] = Field(default_factory=list, description="Semantic tags")
