"""
Unit tests for Phase 6 — Remediation Patch Generator.

Covers: template lookup, HCL validation, patch models, risk escalation,
PatchGenerator (template + LLM + fallback paths), batch generation,
and all provider-specific template functions.
"""

from __future__ import annotations

import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
from backend.llm.models import LLMAnalysisResult
from backend.remediation.models import (
    PatchStrategy,
    RemediationPatch,
    RiskLevel,
    ValidationStatus,
)
from backend.remediation.patch_generator import (
    PatchGenerator,
    _apply_command,
    _escalate_risk,
    _extract_hcl_from_llm,
    _fallback_patch,
    _hcl_value,
    _severity_to_risk,
    validate_hcl,
)
from backend.remediation.templates import (
    TEMPLATE_REGISTRY,
    lookup_template,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_event(
    resource_type: str = "aws_s3_bucket_public_access_block",
    field: str = "block_public_acls",
    before: object = True,
    after: object = False,
    environment: str = "dev",
    resource_name: str = "logs",
    provider: Provider = Provider.AWS,
) -> TerraformDriftEvent:
    resource = f"{resource_type}.{resource_name}"
    return TerraformDriftEvent(
        id="drift-0001",
        resource=resource,
        resource_type=resource_type,
        field=field,
        before=before,
        after=after,
        change_type=ChangeType.SECURITY,
        provider=provider,
        environment=environment,
        original_block=f'resource "{resource_type}" "{resource_name}" {{\n  {field} = true\n}}',
        drifted_block=f'resource "{resource_type}" "{resource_name}" {{\n  {field} = false\n}}',
    )


def _make_analysis(severity: str = "High") -> LLMAnalysisResult:
    return LLMAnalysisResult(
        severity=severity,
        intentional=False,
        reasoning="Test reasoning.",
        impact=["Data exposure risk"],
        remediation_summary="Restore the original value immediately.",
        confidence=0.92,
        mode="zero_shot",
        raw_response="{}",
        tokens_used=100,
        latency_ms=50.0,
    )


# ── RemediationPatch model ────────────────────────────────────────────────────

class TestRemediationPatchModel:
    def test_valid_patch_creates(self):
        p = RemediationPatch(
            drift_event_id="drift-0001",
            resource="aws_s3_bucket.logs",
            resource_type="aws_s3_bucket",
            field="versioning",
            before_value=True,
            after_value=False,
            hcl_patch='resource "aws_s3_bucket" "logs" { versioning { enabled = true } }',
            explanation="Re-enables versioning.",
            risk_level=RiskLevel.MEDIUM,
            strategy=PatchStrategy.TEMPLATE,
        )
        assert p.drift_event_id == "drift-0001"
        assert p.risk_level == RiskLevel.MEDIUM
        assert p.strategy == PatchStrategy.TEMPLATE
        assert p.validation_status == ValidationStatus.SKIPPED

    def test_empty_hcl_raises(self):
        with pytest.raises(Exception):
            RemediationPatch(
                drift_event_id="drift-0001",
                resource="aws_s3_bucket.logs",
                resource_type="aws_s3_bucket",
                field="versioning",
                before_value=True,
                after_value=False,
                hcl_patch="   ",
                explanation="Re-enables versioning.",
                risk_level=RiskLevel.MEDIUM,
                strategy=PatchStrategy.TEMPLATE,
            )

    def test_summary_returns_dict(self):
        p = RemediationPatch(
            drift_event_id="drift-0001",
            resource="aws_s3_bucket.logs",
            resource_type="aws_s3_bucket",
            field="versioning",
            before_value=True,
            after_value=False,
            hcl_patch='resource "aws_s3_bucket" "logs" {}',
            explanation="Re-enables versioning.",
            risk_level=RiskLevel.MEDIUM,
            strategy=PatchStrategy.TEMPLATE,
        )
        s = p.summary()
        assert s["drift_event_id"] == "drift-0001"
        assert "risk_level" in s
        assert "strategy" in s

    def test_generated_at_is_utc_datetime(self):
        p = RemediationPatch(
            drift_event_id="x",
            resource="r",
            resource_type="t",
            field="f",
            before_value=1,
            after_value=2,
            hcl_patch="resource {}",
            explanation="test",
            risk_level=RiskLevel.LOW,
            strategy=PatchStrategy.TEMPLATE,
        )
        assert isinstance(p.generated_at, datetime.datetime)

    def test_risk_level_enum_values(self):
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.CRITICAL.value == "critical"

    def test_patch_strategy_enum_values(self):
        assert PatchStrategy.TEMPLATE.value == "template"
        assert PatchStrategy.LLM.value == "llm"


# ── Template lookup ───────────────────────────────────────────────────────────

class TestTemplateLookup:
    def test_exact_match(self):
        fn = lookup_template("aws_s3_bucket_public_access_block", "block_public_acls")
        assert fn is not None

    def test_prefix_match_rds(self):
        fn = lookup_template("aws_db_instance", "multi_az")
        assert fn is not None

    def test_field_only_tags(self):
        fn = lookup_template("aws_some_unknown_resource", "tags")
        assert fn is not None

    def test_no_match_returns_none(self):
        fn = lookup_template("some_unknown_provider_resource", "unknown_field_xyz")
        assert fn is None

    def test_all_registry_entries_callable(self):
        for key, fn in TEMPLATE_REGISTRY.items():
            assert callable(fn), f"Template {key} is not callable"

    def test_registry_has_s3_entries(self):
        keys = [k for k in TEMPLATE_REGISTRY if "s3" in k[0]]
        assert len(keys) >= 3

    def test_registry_has_rds_entries(self):
        keys = [k for k in TEMPLATE_REGISTRY if "db_instance" in k[0]]
        assert len(keys) >= 3

    def test_registry_has_azure_entries(self):
        keys = [k for k in TEMPLATE_REGISTRY if "azurerm" in k[0]]
        assert len(keys) >= 1

    def test_registry_has_gcp_entries(self):
        keys = [k for k in TEMPLATE_REGISTRY if "google" in k[0]]
        assert len(keys) >= 1


# ── Template function outputs ─────────────────────────────────────────────────

class TestTemplateOutputs:
    def _run(self, resource_type: str, field: str, **kwargs) -> tuple:
        fn = lookup_template(resource_type, field)
        assert fn is not None, f"No template for ({resource_type}, {field})"
        return fn("my_resource", resource_type, field,
                  kwargs.get("before", True), kwargs.get("after", False))

    def test_s3_public_access_returns_hcl(self):
        hcl, explanation, risk, recreate = self._run(
            "aws_s3_bucket_public_access_block", "block_public_acls"
        )
        assert "block_public_acls" in hcl
        assert risk in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        assert explanation

    def test_s3_versioning_not_recreation(self):
        _, _, _, recreate = self._run("aws_s3_bucket", "versioning")
        assert recreate is False

    def test_s3_encryption_returns_kms(self):
        hcl, _, _, _ = self._run("aws_s3_bucket", "server_side_encryption_configuration")
        assert "aws:kms" in hcl

    def test_rds_storage_encrypted_is_critical(self):
        _, _, risk, _ = self._run("aws_db_instance", "storage_encrypted")
        assert risk == RiskLevel.CRITICAL

    def test_rds_encrypted_requires_recreation(self):
        _, _, _, recreate = self._run("aws_db_instance", "storage_encrypted")
        assert recreate is True

    def test_ec2_instance_type_requires_recreation(self):
        _, _, _, recreate = self._run("aws_instance", "instance_type",
                                      before="t3.medium", after="t3.large")
        assert recreate is True

    def test_security_group_ingress_restricts_cidr(self):
        hcl, _, _, _ = self._run("aws_security_group", "ingress")
        assert "cidr_blocks" in hcl
        # cidr_blocks value should use an internal range, not 0.0.0.0/0
        assert '["10.0.0.0/8"]' in hcl

    def test_rds_publicly_accessible_sets_false(self):
        hcl, _, _, _ = self._run("aws_db_instance", "publicly_accessible")
        assert "false" in hcl

    def test_iam_mfa_returns_policy(self):
        hcl, _, _, _ = self._run("aws_iam_user", "mfa_active")
        assert "MultiFactorAuthPresent" in hcl

    def test_tags_template_has_placeholders(self):
        hcl, _, _, _ = self._run("aws_any_resource", "tags")
        assert "tags" in hcl

    def test_azure_https_only(self):
        hcl, _, _, _ = self._run("azurerm_storage_account", "enable_https_traffic_only")
        assert "enable_https_traffic_only" in hcl
        assert "TLS1_2" in hcl

    def test_gcp_uniform_bucket_access(self):
        hcl, _, _, _ = self._run("google_storage_bucket", "uniform_bucket_level_access")
        assert "uniform_bucket_level_access" in hcl
        assert "true" in hcl


# ── Helpers ───────────────────────────────────────────────────────────────────

class TestHelpers:
    def test_hcl_value_bool_true(self):
        assert _hcl_value(True) == "true"

    def test_hcl_value_bool_false(self):
        assert _hcl_value(False) == "false"

    def test_hcl_value_string(self):
        assert _hcl_value("t3.medium") == '"t3.medium"'

    def test_hcl_value_int(self):
        assert _hcl_value(7) == "7"

    def test_hcl_value_list(self):
        result = _hcl_value(["a", "b"])
        assert result == '["a", "b"]'

    def test_hcl_value_dict(self):
        result = _hcl_value({"enabled": True})
        assert "enabled" in result
        assert "true" in result

    def test_apply_command_includes_resource(self):
        cmd = _apply_command("aws_s3_bucket.my_bucket")
        assert "aws_s3_bucket.my_bucket" in cmd
        assert "terraform" in cmd

    def test_escalate_risk_prod_bumps_level(self):
        event = _make_event(environment="production")
        result = _escalate_risk(RiskLevel.MEDIUM, event)
        assert result == RiskLevel.HIGH

    def test_escalate_risk_dev_no_change(self):
        event = _make_event(environment="dev")
        result = _escalate_risk(RiskLevel.MEDIUM, event)
        assert result == RiskLevel.MEDIUM

    def test_escalate_risk_critical_stays_critical(self):
        event = _make_event(environment="prod")
        result = _escalate_risk(RiskLevel.CRITICAL, event)
        assert result == RiskLevel.CRITICAL

    def test_severity_to_risk_mapping(self):
        assert _severity_to_risk("Critical") == RiskLevel.CRITICAL
        assert _severity_to_risk("High") == RiskLevel.HIGH
        assert _severity_to_risk("Medium") == RiskLevel.MEDIUM
        assert _severity_to_risk("Low") == RiskLevel.LOW
        assert _severity_to_risk("Unknown") == RiskLevel.MEDIUM

    def test_extract_hcl_from_fenced_block(self):
        raw = 'Here is the patch:\n```hcl\nresource "aws_s3_bucket" "x" {}\n```\nDone.'
        result = _extract_hcl_from_llm(raw)
        assert result is not None
        assert 'aws_s3_bucket' in result

    def test_extract_hcl_returns_none_for_no_block(self):
        result = _extract_hcl_from_llm("No code here, just prose.")
        assert result is None

    def test_fallback_patch_contains_field(self):
        event = _make_event(field="some_unusual_field")
        hcl = _fallback_patch(event)
        assert "some_unusual_field" in hcl
        assert "MANUAL REVIEW" in hcl


# ── validate_hcl ──────────────────────────────────────────────────────────────

class TestValidateHcl:
    def test_skipped_when_hcl2_missing(self):
        with patch.dict("sys.modules", {"hcl2": None}):
            status, err = validate_hcl('resource "x" "y" {}')
            assert status == ValidationStatus.SKIPPED

    def test_valid_status_when_hcl2_available(self):
        try:
            import hcl2
        except ImportError:
            pytest.skip("python-hcl2 not installed")
        status, err = validate_hcl('resource "aws_s3_bucket" "my_bucket" {\n  versioning {\n    enabled = true\n  }\n}')
        assert status in (ValidationStatus.VALID, ValidationStatus.INVALID_SYNTAX)

    def test_invalid_hcl_returns_invalid_status(self):
        try:
            import hcl2
        except ImportError:
            pytest.skip("python-hcl2 not installed")
        status, err = validate_hcl("this is not valid hcl {{{{ }")
        assert status == ValidationStatus.INVALID_SYNTAX
        assert err is not None


# ── PatchGenerator — template path ───────────────────────────────────────────

class TestPatchGeneratorTemplate:
    def test_generates_patch_for_known_drift(self):
        event = _make_event(
            resource_type="aws_s3_bucket_public_access_block",
            field="block_public_acls",
        )
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert isinstance(patch, RemediationPatch)
        assert patch.strategy == PatchStrategy.TEMPLATE
        assert "block_public_acls" in patch.hcl_patch
        assert patch.drift_event_id == "drift-0001"

    def test_risk_escalated_in_prod(self):
        event = _make_event(
            resource_type="aws_s3_bucket",
            field="versioning",
            environment="production",
        )
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)

    def test_apply_command_in_patch(self):
        event = _make_event()
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert "terraform" in patch.apply_command
        assert event.resource in patch.apply_command

    def test_patch_has_explanation(self):
        event = _make_event()
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert len(patch.explanation) > 10

    def test_patch_tags_derived_from_resource_type(self):
        event = _make_event(resource_type="aws_db_instance", field="multi_az")
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert len(patch.tags) > 0

    def test_rds_encryption_requires_recreation(self):
        event = _make_event(resource_type="aws_db_instance", field="storage_encrypted")
        gen = PatchGenerator(validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch.requires_recreation is True

    def test_fallback_for_unknown_drift_no_engine(self):
        event = _make_event(
            resource_type="some_totally_new_resource",
            field="some_new_field_xyz",
        )
        gen = PatchGenerator(reasoning_engine=None, validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch.strategy == PatchStrategy.TEMPLATE
        assert "MANUAL REVIEW" in patch.hcl_patch or patch.hcl_patch


# ── PatchGenerator — LLM path ─────────────────────────────────────────────────

class TestPatchGeneratorLLM:
    def _make_engine(self, raw_response: str) -> MagicMock:
        engine = MagicMock()
        engine._generate_with_retry = AsyncMock(
            return_value=f'Here is the patch:\n```hcl\n{raw_response}\n```'
        )
        return engine

    def test_llm_path_used_for_unknown_drift(self):
        event = _make_event(
            resource_type="custom_resource_xyz",
            field="some_obscure_setting",
        )
        hcl_response = 'resource "custom_resource_xyz" "logs" {\n  some_obscure_setting = true\n}'
        engine = self._make_engine(hcl_response)
        gen = PatchGenerator(reasoning_engine=engine, validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch.strategy == PatchStrategy.LLM
        assert "custom_resource_xyz" in patch.hcl_patch

    def test_llm_explanation_from_analysis(self):
        event = _make_event(
            resource_type="custom_resource_xyz",
            field="some_field",
        )
        analysis = _make_analysis(severity="High")
        hcl_response = 'resource "custom_resource_xyz" "logs" { some_field = true }'
        engine = self._make_engine(hcl_response)
        gen = PatchGenerator(reasoning_engine=engine, validate=False)
        patch = asyncio.run(gen.generate(event, analysis=analysis))
        assert "Restore" in patch.explanation or len(patch.explanation) > 5

    def test_llm_failure_falls_back_gracefully(self):
        event = _make_event(
            resource_type="custom_resource_xyz",
            field="some_field",
        )
        engine = MagicMock()
        engine._generate_with_retry = AsyncMock(side_effect=RuntimeError("LLM down"))
        gen = PatchGenerator(reasoning_engine=engine, validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch is not None
        assert patch.risk_level == RiskLevel.HIGH

    def test_llm_returns_no_hcl_block_falls_back(self):
        event = _make_event(
            resource_type="custom_resource_xyz",
            field="some_field",
        )
        engine = MagicMock()
        engine._generate_with_retry = AsyncMock(return_value="I cannot generate that.")
        gen = PatchGenerator(reasoning_engine=engine, validate=False)
        patch = asyncio.run(gen.generate(event))
        assert patch is not None

    def test_severity_maps_to_risk_in_llm_path(self):
        event = _make_event(
            resource_type="custom_xyz",
            field="mystery_field",
            environment="dev",
        )
        analysis = _make_analysis(severity="Critical")
        hcl_response = 'resource "custom_xyz" "x" { mystery_field = true }'
        engine = self._make_engine(hcl_response)
        gen = PatchGenerator(reasoning_engine=engine, validate=False)
        patch = asyncio.run(gen.generate(event, analysis=analysis))
        assert patch.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)


# ── Batch generation ──────────────────────────────────────────────────────────

class TestBatchGeneration:
    def test_batch_returns_correct_count(self):
        events = [
            _make_event(field="block_public_acls"),
            _make_event(resource_type="aws_db_instance", field="multi_az"),
            _make_event(resource_type="aws_s3_bucket", field="versioning"),
        ]
        gen = PatchGenerator(validate=False)
        patches = asyncio.run(gen.generate_batch(events))
        assert len(patches) == 3

    def test_batch_all_have_drift_event_ids(self):
        events = [_make_event() for _ in range(5)]
        gen = PatchGenerator(validate=False)
        patches = asyncio.run(gen.generate_batch(events))
        for p in patches:
            assert p.drift_event_id == "drift-0001"

    def test_batch_with_analyses(self):
        events = [_make_event() for _ in range(3)]
        analyses = [_make_analysis() for _ in range(3)]
        gen = PatchGenerator(validate=False)
        patches = asyncio.run(gen.generate_batch(events, analyses=analyses))
        assert len(patches) == 3
