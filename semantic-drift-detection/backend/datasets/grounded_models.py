"""Models for the grounded (policy-anchored) drift training dataset."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field

from backend.drift_detection.models import Provider, Severity


class DriftDirection(str, Enum):
    """Direction of a configuration change relative to the governing policy."""

    INTRODUCE = "introduce"   # compliant → violating  (risk increases → policy severity)
    REMEDIATE = "remediate"   # violating → compliant  (risk removed → Low / 0)
    BENIGN = "benign"         # cosmetic change (naming/tags) → no security impact


class GroundedDriftExample(BaseModel):
    """
    A single policy-anchored labeled drift example.

    Labels describe the CURRENT (after) state:
      * severity   — categorical (Critical/High/Medium/Low)
      * risk_score — 0–10 fine-grained score (from the governing policy's risk score)

    Split key is `policy_uid`: every example from one policy lands in a single
    split, so no policy (and no config text) leaks across train/eval/test.
    """

    id: str = Field(..., description="Unique example id, e.g. gd_00001")
    policy_uid: str = Field(..., description="Governing policy (grounding link + split key)")
    source_id: str = Field(..., description="Native scanner id (e.g. KICS query id)")
    provider: Provider = Field(default=Provider.AWS)
    resource_type: str = Field(..., description="Primary Terraform resource type")
    direction: DriftDirection = Field(...)
    before_config: str = Field(..., description="HCL before the change")
    after_config: str = Field(..., description="HCL after the change (the assessed state)")
    severity: Severity = Field(..., description="Severity of the after state")
    risk_score: float = Field(..., ge=0.0, le=10.0, description="0–10 risk of the after state")
    cwe: str = Field(default="")
    category: str = Field(default="")
    title: str = Field(default="", description="Governing policy title")
    rationale: str = Field(default="", description="Why the after state is (un)safe")
    remediation: str = Field(default="", description="Remediation guidance")
    reference_url: str = Field(default="")
    origin: str = Field(default="kics_fixture", description="kics_fixture | corpus_scan")
    split: str = Field(default="train", description="train | eval | test")
