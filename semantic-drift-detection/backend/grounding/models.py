"""Pydantic models for the grounding / label-authority knowledge base."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field

from backend.drift_detection.models import Provider, Severity


class PolicySource(str, Enum):
    """Independent scanner a policy record originates from."""

    KICS = "kics"
    CHECKOV = "checkov"
    TFSEC = "tfsec"


# Raw scanner severity strings → the project's 4-level Severity scale.
# KICS emits INFO/TRACE which the project does not model → folded into Low.
_SEVERITY_MAP: dict[str, Severity] = {
    "CRITICAL": Severity.CRITICAL,
    "HIGH": Severity.HIGH,
    "MEDIUM": Severity.MEDIUM,
    "LOW": Severity.LOW,
    "INFO": Severity.LOW,
    "TRACE": Severity.LOW,
}


def normalize_severity(raw: str | None) -> Severity | None:
    """Map a raw scanner severity to the project Severity scale (None if unknown)."""
    if not raw:
        return None
    return _SEVERITY_MAP.get(raw.strip().upper())


class PolicyRecord(BaseModel):
    """A single security/compliance policy from an external scanner (the label authority)."""

    policy_uid: str = Field(..., description="Unique KB id, e.g. kics:afecd1f1 or checkov:CKV_AWS_233")
    source: PolicySource = Field(..., description="Originating scanner")
    source_id: str = Field(..., description="Native id in the source tool")
    title: str = Field(..., description="Human-readable policy title")
    severity: Severity | None = Field(default=None, description="Normalized severity (None if the source has none)")
    severity_raw: str = Field(default="", description="Original severity string from the source")
    category: str = Field(default="", description="Policy category / classification")
    provider: Provider = Field(default=Provider.AWS, description="Cloud provider")
    platform: str = Field(default="Terraform", description="IaC platform")
    resource_types: list[str] = Field(default_factory=list, description="Terraform resource types the policy governs")
    description: str = Field(default="", description="What the policy checks / rationale")
    remediation: str = Field(default="", description="Recommended remediation guidance")
    cwe: str = Field(default="", description="CWE id where provided (KICS)")
    risk_score: float | None = Field(default=None, description="Source risk score (KICS)")
    reference_url: str = Field(default="", description="Documentation / reference URL")
    example_violating: list[str] = Field(
        default_factory=list, description="Repo-relative paths to violating (.tf) examples"
    )
    example_compliant: list[str] = Field(
        default_factory=list, description="Repo-relative paths to compliant (.tf) examples"
    )
    source_path: str = Field(default="", description="Repo-relative path to the policy definition")


class GroundingKB(BaseModel):
    """The full grounding knowledge base — the label authority for training + RAG."""

    version: str = Field(default="0.1.0")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(tz=timezone.utc))
    providers: list[str] = Field(default_factory=list)
    records: list[PolicyRecord] = Field(default_factory=list)

    # ── Aggregations (for reporting / QA) ────────────────────────────────────────

    def by_severity(self) -> dict[str, int]:
        return dict(Counter(r.severity.value if r.severity else "Unlabelled" for r in self.records))

    def by_source(self) -> dict[str, int]:
        return dict(Counter(r.source.value for r in self.records))

    def by_provider(self) -> dict[str, int]:
        return dict(Counter(r.provider.value for r in self.records))

    def severity_labelled_count(self) -> int:
        return sum(1 for r in self.records if r.severity is not None)

    def resource_index(self) -> dict[str, list[dict]]:
        """resource_type → [{policy_uid, source, severity, title}] — the label lookup."""
        index: dict[str, list[dict]] = {}
        for r in self.records:
            for rt in r.resource_types:
                index.setdefault(rt, []).append(
                    {
                        "policy_uid": r.policy_uid,
                        "source": r.source.value,
                        "severity": r.severity.value if r.severity else None,
                        "title": r.title,
                    }
                )
        return dict(sorted(index.items()))
