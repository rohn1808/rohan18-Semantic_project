"""
Rule-Based Drift Engine — Approach A (research baseline).

Deterministic heuristic rules that classify TerraformDriftEvents by severity.
This is the baseline system against which zero-shot (B) and fine-tuned (C)
LLM approaches are compared in the evaluation framework.

Each rule encodes a single security/compliance concern and outputs a
RuleResult with severity, confidence, and human-readable rationale.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from backend.drift_detection.models import ChangeType, Provider, Severity, TerraformDriftEvent
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── RuleResult ────────────────────────────────────────────────────────────────

@dataclass
class RuleResult:
    """Output of a single rule evaluation against a drift event."""

    rule_id: str
    rule_name: str
    resource: str
    severity: Severity
    confidence: float          # 0.0 – 1.0
    rationale: str
    remediation_hint: str
    matched: bool = True
    change_type: ChangeType = ChangeType.UNKNOWN


# ── RuleDefinition ────────────────────────────────────────────────────────────

@dataclass
class RuleDefinition:
    """
    A single rule in the registry.

    predicate    — returns True when this rule fires on a drift event
    severity     — assigned severity when matched
    confidence   — static confidence score (rules are deterministic)
    rationale_fn — builds a human-readable explanation from the event
    remediation  — one-line fix hint
    change_type  — semantic category of this drift type
    """

    rule_id: str
    rule_name: str
    severity: Severity
    confidence: float
    predicate: Callable[[TerraformDriftEvent], bool]
    rationale_fn: Callable[[TerraformDriftEvent], str]
    remediation: str
    change_type: ChangeType = ChangeType.UNKNOWN
    tags: list[str] = field(default_factory=list)


# ── Predicate helpers ─────────────────────────────────────────────────────────

def _is_open_cidr(value: Any) -> bool:
    """True if value contains an unrestricted CIDR (0.0.0.0/0 or ::/0)."""
    if isinstance(value, str):
        return value in ("0.0.0.0/0", "::/0")
    if isinstance(value, list):
        return any(_is_open_cidr(v) for v in value)
    if isinstance(value, dict):
        return any(_is_open_cidr(v) for v in value.values())
    return False


def _val_changed_to(event: TerraformDriftEvent, target: Any) -> bool:
    return event.after == target


def _val_changed_from(event: TerraformDriftEvent, source: Any) -> bool:
    return event.before == source


def _field_matches(event: TerraformDriftEvent, pattern: str) -> bool:
    return bool(re.search(pattern, event.field, re.IGNORECASE))


def _contains_wildcard_action(value: Any) -> bool:
    """True if an IAM policy value contains a wildcard action ('*' or 'iam:*')."""
    if isinstance(value, str):
        return value in ("*", "iam:*", "s3:*", "ec2:*", "rds:*")
    if isinstance(value, list):
        return any(_contains_wildcard_action(v) for v in value)
    if isinstance(value, dict):
        return any(_contains_wildcard_action(v) for v in value.values())
    return False


# ── Rule definitions ──────────────────────────────────────────────────────────

_RULES: list[RuleDefinition] = [

    # ── S3 ───────────────────────────────────────────────────────────────────

    RuleDefinition(
        rule_id="S3-001",
        rule_name="s3_public_access_block_disabled",
        severity=Severity.CRITICAL,
        confidence=0.97,
        change_type=ChangeType.SECURITY,
        tags=["s3", "public-access", "cis", "gdpr"],
        predicate=lambda e: (
            _field_matches(e, r"block_public_acls|block_public_policy|"
                              r"ignore_public_acls|restrict_public_buckets")
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"S3 bucket public access control '{e.field}' was disabled "
            f"(declared: {e.before} → live: {e.after}). "
            "This exposes stored objects to unauthenticated internet access, "
            "risking data breach and GDPR/compliance violations."
        ),
        remediation="Re-enable all four block_public_* flags on the S3 bucket.",
    ),

    RuleDefinition(
        rule_id="S3-002",
        rule_name="s3_acl_set_to_public",
        severity=Severity.CRITICAL,
        confidence=0.95,
        change_type=ChangeType.SECURITY,
        tags=["s3", "acl", "public-access"],
        predicate=lambda e: (
            _field_matches(e, r"^acl$")
            and isinstance(e.after, str)
            and e.after in ("public-read", "public-read-write", "authenticated-read")
        ),
        rationale_fn=lambda e: (
            f"S3 bucket ACL changed from '{e.before}' to '{e.after}'. "
            "A public ACL grants unauthenticated read or write access to all objects."
        ),
        remediation="Set ACL back to 'private' and use bucket policies for access control.",
    ),

    RuleDefinition(
        rule_id="S3-003",
        rule_name="s3_versioning_disabled",
        severity=Severity.MEDIUM,
        confidence=0.88,
        change_type=ChangeType.COMPLIANCE,
        tags=["s3", "versioning", "backup"],
        predicate=lambda e: (
            _field_matches(e, r"versioning.*status|status.*versioning")
            and isinstance(e.after, str)
            and e.after.lower() in ("disabled", "suspended")
        ),
        rationale_fn=lambda e: (
            f"S3 versioning was changed from '{e.before}' to '{e.after}'. "
            "Disabling versioning removes the ability to recover from accidental deletes."
        ),
        remediation="Re-enable versioning: set versioning_configuration.status = 'Enabled'.",
    ),

    # ── Encryption ────────────────────────────────────────────────────────────

    RuleDefinition(
        rule_id="ENC-001",
        rule_name="encryption_at_rest_removed",
        severity=Severity.HIGH,
        confidence=0.96,
        change_type=ChangeType.ENCRYPTION,
        tags=["encryption", "at-rest", "kms", "cis"],
        predicate=lambda e: (
            _field_matches(e, r"encrypt|storage_encrypted|kms_key")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"Encryption at rest was disabled on '{e.resource}' "
            f"(field: {e.field}, was: {e.before}, now: {e.after}). "
            "Data is now stored unencrypted, violating most compliance frameworks."
        ),
        remediation="Re-enable encryption and ensure a KMS key is attached.",
    ),

    RuleDefinition(
        rule_id="ENC-002",
        rule_name="ssl_tls_disabled",
        severity=Severity.HIGH,
        confidence=0.94,
        change_type=ChangeType.ENCRYPTION,
        tags=["ssl", "tls", "encryption", "in-transit"],
        predicate=lambda e: (
            _field_matches(e, r"ssl|tls|https|require_ssl|enforce_ssl")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"SSL/TLS enforcement was disabled on '{e.resource}' (field: {e.field}). "
            "Data in transit is no longer encrypted, enabling interception attacks."
        ),
        remediation="Re-enable SSL/TLS enforcement on the resource.",
    ),

    RuleDefinition(
        rule_id="ENC-003",
        rule_name="kms_key_removed",
        severity=Severity.HIGH,
        confidence=0.91,
        change_type=ChangeType.ENCRYPTION,
        tags=["kms", "encryption", "key-management"],
        predicate=lambda e: (
            _field_matches(e, r"kms_key_id|kms_key_arn|master_key")
            and e.before not in (None, "", "null")
            and e.after in (None, "", "null")
        ),
        rationale_fn=lambda e: (
            f"KMS key was removed from '{e.resource}' (field: {e.field}). "
            f"Resource was encrypted with key '{e.before}', now unencrypted or "
            "using a default AWS-managed key without explicit rotation policy."
        ),
        remediation="Restore the KMS key ARN and verify key rotation is enabled.",
    ),

    # ── Network / Security Groups ─────────────────────────────────────────────

    RuleDefinition(
        rule_id="NET-001",
        rule_name="open_ingress_all_traffic",
        severity=Severity.CRITICAL,
        confidence=0.98,
        change_type=ChangeType.NETWORK,
        tags=["security-group", "ingress", "open-port", "cis"],
        predicate=lambda e: (
            _field_matches(e, r"ingress|cidr_block|source_ranges")
            and _is_open_cidr(e.after)
            and not _is_open_cidr(e.before)
        ),
        rationale_fn=lambda e: (
            f"Ingress rule on '{e.resource}' now allows traffic from 0.0.0.0/0 "
            f"(field: {e.field}). This opens the resource to the entire internet, "
            "creating a critical attack surface."
        ),
        remediation=(
            "Restrict CIDR to specific IP ranges. "
            "Use security group references instead of open CIDRs."
        ),
    ),

    RuleDefinition(
        rule_id="NET-002",
        rule_name="open_egress_all_traffic",
        severity=Severity.MEDIUM,
        confidence=0.82,
        change_type=ChangeType.NETWORK,
        tags=["security-group", "egress", "data-exfiltration"],
        predicate=lambda e: (
            _field_matches(e, r"egress")
            and _is_open_cidr(e.after)
            and not _is_open_cidr(e.before)
        ),
        rationale_fn=lambda e: (
            f"Egress rule on '{e.resource}' was changed to allow all outbound traffic "
            f"to 0.0.0.0/0 (field: {e.field}). "
            "Unrestricted egress increases the risk of data exfiltration."
        ),
        remediation="Restrict egress to known destination CIDRs or specific service endpoints.",
    ),

    RuleDefinition(
        rule_id="NET-003",
        rule_name="ssh_open_to_internet",
        severity=Severity.CRITICAL,
        confidence=0.99,
        change_type=ChangeType.NETWORK,
        tags=["ssh", "port-22", "cis", "ingress"],
        predicate=lambda e: (
            _field_matches(e, r"ingress|from_port|to_port|port")
            and _is_open_cidr(e.after)
            and (
                (isinstance(e.after, dict) and e.after.get("from_port") == 22)
                or _field_matches(e, r"22")
            )
        ),
        rationale_fn=lambda e: (
            f"SSH (port 22) is now open to the internet on '{e.resource}'. "
            "This is a primary attack vector for brute-force and credential stuffing attacks."
        ),
        remediation="Remove 0.0.0.0/0 from SSH ingress. Use a bastion host or VPN.",
    ),

    RuleDefinition(
        rule_id="NET-004",
        rule_name="rdp_open_to_internet",
        severity=Severity.CRITICAL,
        confidence=0.99,
        change_type=ChangeType.NETWORK,
        tags=["rdp", "port-3389", "windows", "ingress"],
        predicate=lambda e: (
            _field_matches(e, r"ingress|from_port|to_port|port")
            and _is_open_cidr(e.after)
            and (
                (isinstance(e.after, dict) and e.after.get("from_port") == 3389)
                or _field_matches(e, r"3389")
            )
        ),
        rationale_fn=lambda e: (
            f"RDP (port 3389) is now open to the internet on '{e.resource}'. "
            "RDP exposure is routinely exploited in ransomware campaigns."
        ),
        remediation="Remove 0.0.0.0/0 from RDP ingress. Use VPN or AWS Systems Manager.",
    ),

    # ── IAM ───────────────────────────────────────────────────────────────────

    RuleDefinition(
        rule_id="IAM-001",
        rule_name="iam_wildcard_action",
        severity=Severity.HIGH,
        confidence=0.93,
        change_type=ChangeType.IAM,
        tags=["iam", "privilege-escalation", "wildcard", "cis"],
        predicate=lambda e: (
            _field_matches(e, r"action|policy|permission")
            and _contains_wildcard_action(e.after)
            and not _contains_wildcard_action(e.before)
        ),
        rationale_fn=lambda e: (
            f"IAM policy on '{e.resource}' now contains a wildcard action "
            f"(field: {e.field}, after: {e.after}). "
            "Wildcard actions grant excessive permissions violating least-privilege principle."
        ),
        remediation=(
            "Replace '*' with specific actions required by the service. "
            "Apply least-privilege IAM policy."
        ),
    ),

    RuleDefinition(
        rule_id="IAM-002",
        rule_name="iam_assume_role_star_principal",
        severity=Severity.CRITICAL,
        confidence=0.96,
        change_type=ChangeType.IAM,
        tags=["iam", "assume-role", "principal", "privilege-escalation"],
        predicate=lambda e: (
            _field_matches(e, r"assume_role|trust_policy|principal")
            and isinstance(e.after, str)
            and e.after == "*"
        ),
        rationale_fn=lambda e: (
            f"IAM assume-role policy on '{e.resource}' now trusts all principals ('*'). "
            "Any AWS account can assume this role, enabling full privilege escalation."
        ),
        remediation="Restrict Principal to specific AWS account IDs or service principals.",
    ),

    RuleDefinition(
        rule_id="IAM-003",
        rule_name="mfa_disabled",
        severity=Severity.HIGH,
        confidence=0.92,
        change_type=ChangeType.IAM,
        tags=["iam", "mfa", "authentication", "cis"],
        predicate=lambda e: (
            _field_matches(e, r"mfa|multi_factor|virtual_mfa")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"MFA was disabled on '{e.resource}' (field: {e.field}). "
            "Removing MFA makes accounts vulnerable to credential theft attacks."
        ),
        remediation="Re-enable MFA. Consider enforcing MFA via IAM policy condition.",
    ),

    # ── Logging & Monitoring ──────────────────────────────────────────────────

    RuleDefinition(
        rule_id="LOG-001",
        rule_name="logging_disabled",
        severity=Severity.HIGH,
        confidence=0.90,
        change_type=ChangeType.LOGGING,
        tags=["logging", "audit", "compliance", "cloudtrail"],
        predicate=lambda e: (
            _field_matches(e, r"logging|audit|cloudtrail|log_group|enable_logging")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"Audit logging was disabled on '{e.resource}' (field: {e.field}). "
            "Without logging, security incidents cannot be detected or investigated."
        ),
        remediation="Re-enable logging. Ensure logs are shipped to a centralised SIEM.",
    ),

    RuleDefinition(
        rule_id="LOG-002",
        rule_name="monitoring_disabled",
        severity=Severity.MEDIUM,
        confidence=0.85,
        change_type=ChangeType.LOGGING,
        tags=["monitoring", "cloudwatch", "observability"],
        predicate=lambda e: (
            _field_matches(e, r"monitoring|metrics|alarm|cloudwatch")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"Monitoring was disabled on '{e.resource}' (field: {e.field}). "
            "Reduced observability delays detection of performance degradation and attacks."
        ),
        remediation="Re-enable detailed monitoring and review CloudWatch alarm thresholds.",
    ),

    # ── Database / RDS ────────────────────────────────────────────────────────

    RuleDefinition(
        rule_id="RDS-001",
        rule_name="rds_publicly_accessible",
        severity=Severity.CRITICAL,
        confidence=0.97,
        change_type=ChangeType.NETWORK,
        tags=["rds", "database", "public-access"],
        predicate=lambda e: (
            _field_matches(e, r"publicly_accessible")
            and _val_changed_to(e, True)
        ),
        rationale_fn=lambda e: (
            f"RDS instance '{e.resource}' is now publicly accessible "
            f"(field: {e.field}, before: {e.before}, after: {e.after}). "
            "A publicly accessible database is directly exploitable from the internet."
        ),
        remediation=(
            "Set publicly_accessible = false. "
            "Use a VPC private subnet and a bastion/proxy for database access."
        ),
    ),

    RuleDefinition(
        rule_id="RDS-002",
        rule_name="rds_deletion_protection_removed",
        severity=Severity.HIGH,
        confidence=0.91,
        change_type=ChangeType.COMPLIANCE,
        tags=["rds", "deletion-protection", "availability"],
        predicate=lambda e: (
            _field_matches(e, r"deletion_protection")
            and e.before is True
            and _val_changed_to(e, False)
        ),
        rationale_fn=lambda e: (
            f"Deletion protection was removed from '{e.resource}'. "
            "The database can now be accidentally or maliciously deleted without confirmation."
        ),
        remediation="Re-enable deletion_protection = true on all production RDS instances.",
    ),

    # ── Compute / EC2 ─────────────────────────────────────────────────────────

    RuleDefinition(
        rule_id="EC2-001",
        rule_name="instance_type_changed",
        severity=Severity.MEDIUM,
        confidence=0.80,
        change_type=ChangeType.SCALING,
        tags=["ec2", "instance-type", "cost", "scaling"],
        predicate=lambda e: (
            _field_matches(e, r"instance_type|vm_size|machine_type")
            and e.before != e.after
            and e.before is not None
            and e.after is not None
        ),
        rationale_fn=lambda e: (
            f"Instance type on '{e.resource}' changed from '{e.before}' to '{e.after}'. "
            "Unapproved resizing may indicate runaway cost or performance regression."
        ),
        remediation=(
            "Review whether the new instance type was intentional. "
            "Restore original type if unauthorised."
        ),
    ),

    RuleDefinition(
        rule_id="TAG-001",
        rule_name="required_tag_removed",
        severity=Severity.LOW,
        confidence=0.75,
        change_type=ChangeType.COMPLIANCE,
        tags=["tags", "governance", "cost-allocation"],
        predicate=lambda e: (
            _field_matches(e, r"^tags\.|^labels\.")
            and e.after in (None, "")
            and e.before not in (None, "")
        ),
        rationale_fn=lambda e: (
            f"A required tag was removed from '{e.resource}' (field: {e.field}, "
            f"was: '{e.before}'). "
            "Missing tags break cost allocation, compliance reporting, and auto-remediation."
        ),
        remediation="Restore the missing tag. Enforce mandatory tags via AWS Tag Policies.",
    ),
]


# ── RuleRegistry ──────────────────────────────────────────────────────────────

class RuleRegistry:
    """Immutable index of all registered rules, keyed by rule_id."""

    def __init__(self, rules: list[RuleDefinition]) -> None:
        self._rules: dict[str, RuleDefinition] = {r.rule_id: r for r in rules}

    def get(self, rule_id: str) -> RuleDefinition | None:
        return self._rules.get(rule_id)

    def all_rules(self) -> list[RuleDefinition]:
        return list(self._rules.values())

    def by_severity(self, severity: Severity) -> list[RuleDefinition]:
        return [r for r in self._rules.values() if r.severity == severity]

    def by_tag(self, tag: str) -> list[RuleDefinition]:
        return [r for r in self._rules.values() if tag in r.tags]

    def __len__(self) -> int:
        return len(self._rules)


# ── RuleEngine ────────────────────────────────────────────────────────────────

class RuleEngine:
    """
    Approach A — deterministic rule-based drift classifier.

    Evaluates every registered rule against a TerraformDriftEvent and
    returns a list of matched RuleResults sorted by severity (Critical first).
    When no rules match, returns an empty list (the event is unclassified
    at this layer and escalated to the LLM engine).
    """

    _SEVERITY_ORDER = {
        Severity.CRITICAL: 0,
        Severity.HIGH: 1,
        Severity.MEDIUM: 2,
        Severity.LOW: 3,
    }

    def __init__(self, registry: RuleRegistry | None = None) -> None:
        self.registry = registry or RuleRegistry(_RULES)
        logger.info("rule_engine_initialised", rule_count=len(self.registry))

    def evaluate(self, event: TerraformDriftEvent) -> list[RuleResult]:
        """
        Run all rules against a single drift event.
        Returns matched results sorted Critical → Low.
        """
        results: list[RuleResult] = []

        for rule in self.registry.all_rules():
            try:
                if rule.predicate(event):
                    results.append(
                        RuleResult(
                            rule_id=rule.rule_id,
                            rule_name=rule.rule_name,
                            resource=event.resource,
                            severity=rule.severity,
                            confidence=rule.confidence,
                            rationale=rule.rationale_fn(event),
                            remediation_hint=rule.remediation,
                            change_type=rule.change_type,
                        )
                    )
            except Exception as exc:
                logger.warning(
                    "rule_evaluation_error",
                    rule_id=rule.rule_id,
                    resource=event.resource,
                    error=str(exc),
                )

        results.sort(key=lambda r: self._SEVERITY_ORDER[r.severity])
        logger.info(
            "rule_evaluation_complete",
            resource=event.resource,
            field=event.field,
            matches=len(results),
            top_severity=results[0].severity if results else "none",
        )
        return results

    def evaluate_batch(
        self, events: list[TerraformDriftEvent]
    ) -> dict[str, list[RuleResult]]:
        """
        Evaluate all events. Returns a dict keyed by drift event id.
        Events with no rule matches are included with an empty list.
        """
        return {event.id: self.evaluate(event) for event in events}

    def top_result(self, event: TerraformDriftEvent) -> RuleResult | None:
        """Return only the highest-severity matched rule, or None."""
        results = self.evaluate(event)
        return results[0] if results else None
