"""
Grounding / label-authority package.

Builds a unified knowledge base of IaC security policies from independent,
industry-standard scanners (KICS, Checkov, tfsec/Trivy). The KB provides:

  * an authoritative *severity* label per policy (replacing self-authored labels)
  * rationale + remediation guidance for grounding LLM reasoning (RAG)
  * a resource_type → policy index used to label the training corpus
"""

from backend.grounding.models import (
    GroundingKB,
    PolicyRecord,
    PolicySource,
    normalize_severity,
)

__all__ = [
    "GroundingKB",
    "PolicyRecord",
    "PolicySource",
    "normalize_severity",
]
