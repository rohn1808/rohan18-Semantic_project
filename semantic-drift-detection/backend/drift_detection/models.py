"""Pydantic models for drift detection domain objects."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ChangeType(str, Enum):
    SECURITY = "security"
    NETWORK = "network"
    IAM = "iam"
    ENCRYPTION = "encryption"
    LOGGING = "logging"
    SCALING = "scaling"
    COST = "cost"
    COMPLIANCE = "compliance"
    CONFIGURATION = "configuration"
    UNKNOWN = "unknown"


class Provider(str, Enum):
    AWS = "aws"
    AZURE = "azure"
    GCP = "gcp"
    UNKNOWN = "unknown"


class Severity(str, Enum):
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class TerraformDriftEvent(BaseModel):
    """A single detected drift between declared and actual infrastructure state."""

    id: str = Field(..., description="Unique drift event identifier")
    resource: str = Field(..., description="Terraform resource address e.g. aws_s3_bucket.logs")
    resource_type: str = Field(..., description="Terraform resource type e.g. aws_s3_bucket")
    field: str = Field(..., description="The attribute that changed")
    before: Any = Field(..., description="Value before drift")
    after: Any = Field(..., description="Value after drift (current state)")
    change_type: ChangeType = Field(default=ChangeType.UNKNOWN)
    provider: Provider = Field(default=Provider.UNKNOWN)
    environment: str = Field(default="unknown", description="prod / staging / dev")
    original_block: str = Field(default="", description="Raw HCL of the declared resource")
    drifted_block: str = Field(default="", description="Raw HCL of the drifted resource")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ParsedResource(BaseModel):
    """Normalized representation of a single Terraform resource."""

    resource_type: str
    resource_name: str
    address: str
    attributes: dict[str, Any]
    raw_hcl: str = ""
    provider: Provider = Provider.UNKNOWN
