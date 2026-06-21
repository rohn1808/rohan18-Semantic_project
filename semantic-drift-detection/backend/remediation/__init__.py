"""Remediation patch generation — templates, LLM-assisted, and validation."""

from backend.remediation.models import (
    PatchStrategy,
    RemediationPatch,
    RiskLevel,
    ValidationStatus,
)
from backend.remediation.patch_generator import PatchGenerator, validate_hcl
from backend.remediation.templates import TEMPLATE_REGISTRY, lookup_template

__all__ = [
    "PatchGenerator",
    "RemediationPatch",
    "PatchStrategy",
    "RiskLevel",
    "ValidationStatus",
    "validate_hcl",
    "TEMPLATE_REGISTRY",
    "lookup_template",
]
