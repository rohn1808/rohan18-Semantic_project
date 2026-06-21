"""Unit tests for the Rule-Based Drift Engine — Approach A baseline (Phase 2)."""

import uuid
from datetime import datetime

import pytest

from backend.drift_detection.models import ChangeType, Provider, Severity, TerraformDriftEvent
from backend.drift_detection.rule_engine import (
    RuleEngine,
    RuleRegistry,
    RuleResult,
    _RULES,
    _contains_wildcard_action,
    _is_open_cidr,
)


# ── Fixture helpers ───────────────────────────────────────────────────────────

def make_event(
    resource: str = "aws_s3_bucket.logs",
    resource_type: str = "aws_s3_bucket",
    field: str = "block_public_acls",
    before: object = True,
    after: object = False,
    provider: Provider = Provider.AWS,
    change_type: ChangeType = ChangeType.SECURITY,
) -> TerraformDriftEvent:
    return TerraformDriftEvent(
        id=f"drift-{uuid.uuid4().hex[:8]}",
        resource=resource,
        resource_type=resource_type,
        field=field,
        before=before,
        after=after,
        provider=provider,
        change_type=change_type,
        environment="prod",
        timestamp=datetime(2025, 6, 1, 12, 0, 0),
    )


@pytest.fixture
def engine() -> RuleEngine:
    return RuleEngine()


# ── Helper function tests ─────────────────────────────────────────────────────

class TestHelpers:
    def test_is_open_cidr_ipv4(self):
        assert _is_open_cidr("0.0.0.0/0") is True

    def test_is_open_cidr_ipv6(self):
        assert _is_open_cidr("::/0") is True

    def test_is_open_cidr_private_range(self):
        assert _is_open_cidr("10.0.0.0/8") is False

    def test_is_open_cidr_list_contains_open(self):
        assert _is_open_cidr(["10.0.0.0/8", "0.0.0.0/0"]) is True

    def test_is_open_cidr_list_all_private(self):
        assert _is_open_cidr(["10.0.0.0/8", "192.168.0.0/16"]) is False

    def test_is_open_cidr_dict(self):
        assert _is_open_cidr({"cidr": "0.0.0.0/0"}) is True

    def test_is_open_cidr_none(self):
        assert _is_open_cidr(None) is False

    def test_wildcard_action_star(self):
        assert _contains_wildcard_action("*") is True

    def test_wildcard_action_iam_star(self):
        assert _contains_wildcard_action("iam:*") is True

    def test_wildcard_action_specific(self):
        assert _contains_wildcard_action("s3:GetObject") is False

    def test_wildcard_action_in_list(self):
        assert _contains_wildcard_action(["s3:GetObject", "*"]) is True

    def test_wildcard_action_nested_dict(self):
        assert _contains_wildcard_action({"Action": ["s3:PutObject", "iam:*"]}) is True


# ── RuleRegistry ──────────────────────────────────────────────────────────────

class TestRuleRegistry:
    def test_registry_loads_all_rules(self):
        registry = RuleRegistry(_RULES)
        assert len(registry) == len(_RULES)

    def test_registry_get_by_id(self):
        registry = RuleRegistry(_RULES)
        rule = registry.get("S3-001")
        assert rule is not None
        assert rule.rule_name == "s3_public_access_block_disabled"

    def test_registry_get_missing_returns_none(self):
        registry = RuleRegistry(_RULES)
        assert registry.get("NONEXISTENT-999") is None

    def test_registry_by_severity_critical(self):
        registry = RuleRegistry(_RULES)
        critical = registry.by_severity(Severity.CRITICAL)
        assert len(critical) > 0
        assert all(r.severity == Severity.CRITICAL for r in critical)

    def test_registry_by_tag(self):
        registry = RuleRegistry(_RULES)
        s3_rules = registry.by_tag("s3")
        assert len(s3_rules) >= 2

    def test_registry_all_rules_returns_list(self):
        registry = RuleRegistry(_RULES)
        rules = registry.all_rules()
        assert isinstance(rules, list)
        assert len(rules) > 0


# ── S3 Rules ──────────────────────────────────────────────────────────────────

class TestS3Rules:
    def test_s3_001_public_access_block_disabled(self, engine: RuleEngine):
        event = make_event(
            resource="aws_s3_bucket_public_access_block.logs",
            resource_type="aws_s3_bucket_public_access_block",
            field="block_public_acls",
            before=True,
            after=False,
        )
        results = engine.evaluate(event)
        rule_ids = [r.rule_id for r in results]
        assert "S3-001" in rule_ids

    def test_s3_001_severity_is_critical(self, engine: RuleEngine):
        event = make_event(
            field="block_public_policy", before=True, after=False
        )
        results = engine.evaluate(event)
        s3_match = next((r for r in results if r.rule_id == "S3-001"), None)
        assert s3_match is not None
        assert s3_match.severity == Severity.CRITICAL

    def test_s3_001_no_match_when_enabling(self, engine: RuleEngine):
        event = make_event(field="block_public_acls", before=False, after=True)
        results = engine.evaluate(event)
        rule_ids = [r.rule_id for r in results]
        assert "S3-001" not in rule_ids

    def test_s3_002_acl_set_to_public_read(self, engine: RuleEngine):
        event = make_event(
            resource="aws_s3_bucket.data",
            field="acl",
            before="private",
            after="public-read",
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "S3-002" for r in results)

    def test_s3_002_acl_stays_private_no_match(self, engine: RuleEngine):
        event = make_event(field="acl", before="private", after="private")
        results = engine.evaluate(event)
        assert not any(r.rule_id == "S3-002" for r in results)

    def test_s3_003_versioning_disabled(self, engine: RuleEngine):
        event = make_event(
            field="versioning_configuration.status",
            before="Enabled",
            after="Suspended",
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "S3-003" for r in results)


# ── Encryption Rules ──────────────────────────────────────────────────────────

class TestEncryptionRules:
    def test_enc_001_encryption_removed(self, engine: RuleEngine):
        event = make_event(
            resource="aws_db_instance.primary",
            resource_type="aws_db_instance",
            field="storage_encrypted",
            before=True,
            after=False,
            change_type=ChangeType.ENCRYPTION,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "ENC-001" for r in results)

    def test_enc_001_severity_high(self, engine: RuleEngine):
        event = make_event(field="storage_encrypted", before=True, after=False)
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "ENC-001"), None)
        assert match is not None
        assert match.severity == Severity.HIGH

    def test_enc_002_ssl_disabled(self, engine: RuleEngine):
        event = make_event(
            resource="aws_db_instance.primary",
            field="require_ssl",
            before=True,
            after=False,
            change_type=ChangeType.ENCRYPTION,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "ENC-002" for r in results)

    def test_enc_003_kms_key_removed(self, engine: RuleEngine):
        event = make_event(
            resource="aws_s3_bucket.secure",
            field="kms_key_id",
            before="arn:aws:kms:us-east-1:123456789:key/abc-123",
            after=None,
            change_type=ChangeType.ENCRYPTION,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "ENC-003" for r in results)

    def test_enc_003_no_match_when_key_added(self, engine: RuleEngine):
        event = make_event(
            field="kms_key_id",
            before=None,
            after="arn:aws:kms:us-east-1:123456789:key/abc-123",
        )
        results = engine.evaluate(event)
        assert not any(r.rule_id == "ENC-003" for r in results)


# ── Network Rules ─────────────────────────────────────────────────────────────

class TestNetworkRules:
    def test_net_001_open_ingress(self, engine: RuleEngine):
        event = make_event(
            resource="aws_security_group.web",
            resource_type="aws_security_group",
            field="ingress.0.cidr_blocks",
            before=["10.0.0.0/8"],
            after=["0.0.0.0/0"],
            change_type=ChangeType.NETWORK,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "NET-001" for r in results)

    def test_net_001_severity_critical(self, engine: RuleEngine):
        event = make_event(
            field="ingress.0.cidr_blocks",
            before=["10.0.0.0/8"],
            after=["0.0.0.0/0"],
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "NET-001"), None)
        assert match is not None
        assert match.severity == Severity.CRITICAL

    def test_net_001_no_match_when_already_open(self, engine: RuleEngine):
        # If it was already open, it's not a new drift — field unchanged
        event = make_event(
            field="ingress.0.cidr_blocks",
            before=["0.0.0.0/0"],
            after=["0.0.0.0/0"],
        )
        results = engine.evaluate(event)
        assert not any(r.rule_id == "NET-001" for r in results)

    def test_net_002_open_egress(self, engine: RuleEngine):
        event = make_event(
            resource="aws_security_group.db",
            field="egress.0.cidr_blocks",
            before=["10.0.0.0/8"],
            after=["0.0.0.0/0"],
            change_type=ChangeType.NETWORK,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "NET-002" for r in results)

    def test_net_002_severity_medium(self, engine: RuleEngine):
        event = make_event(
            field="egress.0.cidr_blocks",
            before=["10.0.0.0/8"],
            after=["0.0.0.0/0"],
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "NET-002"), None)
        assert match is not None
        assert match.severity == Severity.MEDIUM


# ── IAM Rules ─────────────────────────────────────────────────────────────────

class TestIAMRules:
    def test_iam_001_wildcard_action(self, engine: RuleEngine):
        event = make_event(
            resource="aws_iam_policy.app",
            resource_type="aws_iam_policy",
            field="policy.Statement.0.Action",
            before=["s3:GetObject"],
            after=["*"],
            change_type=ChangeType.IAM,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "IAM-001" for r in results)

    def test_iam_001_severity_high(self, engine: RuleEngine):
        event = make_event(
            field="policy.Statement.0.Action",
            before=["s3:GetObject"],
            after=["*"],
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "IAM-001"), None)
        assert match is not None
        assert match.severity == Severity.HIGH

    def test_iam_002_star_principal(self, engine: RuleEngine):
        event = make_event(
            resource="aws_iam_role.admin",
            field="assume_role_policy.Principal",
            before="arn:aws:iam::123456789012:root",
            after="*",
            change_type=ChangeType.IAM,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "IAM-002" for r in results)

    def test_iam_002_severity_critical(self, engine: RuleEngine):
        event = make_event(
            field="assume_role_policy.Principal",
            before="arn:aws:iam::123456789012:root",
            after="*",
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "IAM-002"), None)
        assert match is not None
        assert match.severity == Severity.CRITICAL

    def test_iam_003_mfa_disabled(self, engine: RuleEngine):
        event = make_event(
            resource="aws_iam_user.admin",
            field="mfa_enabled",
            before=True,
            after=False,
            change_type=ChangeType.IAM,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "IAM-003" for r in results)


# ── Logging Rules ─────────────────────────────────────────────────────────────

class TestLoggingRules:
    def test_log_001_logging_disabled(self, engine: RuleEngine):
        event = make_event(
            resource="aws_s3_bucket.audit",
            field="logging",
            before=True,
            after=False,
            change_type=ChangeType.LOGGING,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "LOG-001" for r in results)

    def test_log_001_severity_high(self, engine: RuleEngine):
        event = make_event(field="enable_logging", before=True, after=False)
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "LOG-001"), None)
        assert match is not None
        assert match.severity == Severity.HIGH

    def test_log_002_monitoring_disabled(self, engine: RuleEngine):
        event = make_event(
            resource="aws_instance.web",
            resource_type="aws_instance",
            field="monitoring",
            before=True,
            after=False,
            change_type=ChangeType.LOGGING,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "LOG-002" for r in results)

    def test_log_002_severity_medium(self, engine: RuleEngine):
        event = make_event(field="monitoring", before=True, after=False)
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "LOG-002"), None)
        assert match is not None
        assert match.severity == Severity.MEDIUM


# ── RDS Rules ─────────────────────────────────────────────────────────────────

class TestRDSRules:
    def test_rds_001_publicly_accessible(self, engine: RuleEngine):
        event = make_event(
            resource="aws_db_instance.primary",
            resource_type="aws_db_instance",
            field="publicly_accessible",
            before=False,
            after=True,
            change_type=ChangeType.NETWORK,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "RDS-001" for r in results)

    def test_rds_001_severity_critical(self, engine: RuleEngine):
        event = make_event(field="publicly_accessible", before=False, after=True)
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "RDS-001"), None)
        assert match is not None
        assert match.severity == Severity.CRITICAL

    def test_rds_002_deletion_protection_removed(self, engine: RuleEngine):
        event = make_event(
            resource="aws_db_instance.primary",
            field="deletion_protection",
            before=True,
            after=False,
            change_type=ChangeType.COMPLIANCE,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "RDS-002" for r in results)


# ── EC2 / Tag Rules ───────────────────────────────────────────────────────────

class TestComputeRules:
    def test_ec2_001_instance_type_changed(self, engine: RuleEngine):
        event = make_event(
            resource="aws_instance.web",
            resource_type="aws_instance",
            field="instance_type",
            before="t3.medium",
            after="t3.xlarge",
            change_type=ChangeType.SCALING,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "EC2-001" for r in results)

    def test_ec2_001_severity_medium(self, engine: RuleEngine):
        event = make_event(
            field="instance_type", before="t3.micro", after="m5.4xlarge"
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "EC2-001"), None)
        assert match is not None
        assert match.severity == Severity.MEDIUM

    def test_tag_001_required_tag_removed(self, engine: RuleEngine):
        event = make_event(
            resource="aws_instance.web",
            field="tags.Environment",
            before="prod",
            after=None,
            change_type=ChangeType.CONFIGURATION,
        )
        results = engine.evaluate(event)
        assert any(r.rule_id == "TAG-001" for r in results)

    def test_tag_001_severity_low(self, engine: RuleEngine):
        event = make_event(
            field="tags.Owner", before="platform-team", after=None
        )
        results = engine.evaluate(event)
        match = next((r for r in results if r.rule_id == "TAG-001"), None)
        assert match is not None
        assert match.severity == Severity.LOW


# ── RuleEngine behaviour ──────────────────────────────────────────────────────

class TestRuleEngineBehaviour:
    def test_no_match_returns_empty_list(self, engine: RuleEngine):
        event = make_event(
            field="some_unknown_field",
            before="value_a",
            after="value_b",
        )
        results = engine.evaluate(event)
        assert results == []

    def test_results_sorted_critical_first(self, engine: RuleEngine):
        # An event that matches both a Critical and a Medium rule
        event = make_event(
            resource="aws_s3_bucket_public_access_block.logs",
            resource_type="aws_s3_bucket_public_access_block",
            field="block_public_acls",
            before=True,
            after=False,
        )
        results = engine.evaluate(event)
        if len(results) > 1:
            severities = [r.severity for r in results]
            order = [RuleEngine._SEVERITY_ORDER[s] for s in severities]
            assert order == sorted(order), "Results must be sorted Critical → Low"

    def test_result_has_all_fields(self, engine: RuleEngine):
        event = make_event(field="block_public_acls", before=True, after=False)
        results = engine.evaluate(event)
        assert len(results) >= 1
        r = results[0]
        assert isinstance(r, RuleResult)
        assert r.rule_id
        assert r.rule_name
        assert r.resource
        assert r.severity in Severity
        assert 0.0 <= r.confidence <= 1.0
        assert len(r.rationale) > 20
        assert len(r.remediation_hint) > 10

    def test_evaluate_batch(self, engine: RuleEngine):
        events = [
            make_event(field="block_public_acls", before=True, after=False),
            make_event(field="monitoring", before=True, after=False),
            make_event(field="unknown_field", before="x", after="y"),
        ]
        batch = engine.evaluate_batch(events)
        assert len(batch) == 3
        # First event has matches, third does not
        assert any(len(v) > 0 for v in batch.values())

    def test_top_result_returns_highest_severity(self, engine: RuleEngine):
        event = make_event(field="block_public_acls", before=True, after=False)
        top = engine.top_result(event)
        assert top is not None
        assert top.severity == Severity.CRITICAL

    def test_top_result_none_when_no_match(self, engine: RuleEngine):
        event = make_event(field="unrelated_field", before="a", after="b")
        top = engine.top_result(event)
        assert top is None

    def test_rationale_contains_resource_name(self, engine: RuleEngine):
        event = make_event(
            resource="aws_s3_bucket_public_access_block.my_bucket",
            field="block_public_acls",
            before=True,
            after=False,
        )
        results = engine.evaluate(event)
        s3_match = next((r for r in results if r.rule_id == "S3-001"), None)
        assert s3_match is not None
        assert "my_bucket" in s3_match.rationale or "block_public_acls" in s3_match.rationale

    def test_confidence_values_in_range(self, engine: RuleEngine):
        for rule in engine.registry.all_rules():
            assert 0.0 <= rule.confidence <= 1.0, (
                f"Rule {rule.rule_id} has confidence {rule.confidence} out of range"
            )
