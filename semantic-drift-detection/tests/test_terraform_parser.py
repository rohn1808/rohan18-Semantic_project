"""Unit tests for the Terraform state acquisition layer (Phase 1)."""

import json
import tempfile
from pathlib import Path

import pytest

from backend.drift_detection.models import ChangeType, Provider
from backend.drift_detection.terraform_parser import (
    DriftExtractor,
    ParsedResource,
    TFConfigParser,
    TFPlanParser,
    TFStateParser,
    _flatten,
    _infer_change_type,
    _infer_provider,
)


# ── Helper fixtures ───────────────────────────────────────────────────────────

SAMPLE_TF = """\
resource "aws_s3_bucket" "logs" {
  bucket = "my-logs-bucket"
  tags = {
    Environment = "prod"
  }
}

resource "aws_s3_bucket_public_access_block" "logs" {
  bucket                  = "my-logs-bucket"
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
"""

SAMPLE_STATE = {
    "version": 4,
    "terraform_version": "1.8.0",
    "resources": [
        {
            "mode": "managed",
            "type": "aws_s3_bucket",
            "name": "logs",
            "instances": [
                {
                    "attributes": {
                        "bucket": "my-logs-bucket",
                        "tags": {"Environment": "prod"},
                    }
                }
            ],
        },
        {
            "mode": "managed",
            "type": "aws_s3_bucket_public_access_block",
            "name": "logs",
            "instances": [
                {
                    "attributes": {
                        "bucket": "my-logs-bucket",
                        "block_public_acls": False,
                        "block_public_policy": False,
                        "ignore_public_acls": False,
                        "restrict_public_buckets": False,
                    }
                }
            ],
        },
    ],
}

SAMPLE_PLAN_LINES = [
    json.dumps({"type": "version", "terraform": "1.8.0"}),
    json.dumps(
        {
            "type": "resource_drift",
            "resource_drift": [
                {
                    "address": "aws_instance.web",
                    "type": "aws_instance",
                    "change": {
                        "actions": ["update"],
                        "before": {"instance_type": "t3.medium", "monitoring": True},
                        "after": {"instance_type": "t3.xlarge", "monitoring": False},
                    },
                }
            ],
        }
    ),
]


# ── _flatten ──────────────────────────────────────────────────────────────────

def test_flatten_simple_dict():
    result = _flatten({"a": 1, "b": 2})
    assert result == {"a": 1, "b": 2}


def test_flatten_nested_dict():
    result = _flatten({"a": {"b": {"c": 42}}})
    assert result["a.b.c"] == 42


def test_flatten_list():
    result = _flatten({"ports": [80, 443]})
    assert result["ports.0"] == 80
    assert result["ports.1"] == 443


def test_flatten_mixed():
    result = _flatten({"ingress": [{"port": 22, "cidr": "0.0.0.0/0"}]})
    assert result["ingress.0.port"] == 22
    assert result["ingress.0.cidr"] == "0.0.0.0/0"


# ── _infer_provider ───────────────────────────────────────────────────────────

def test_infer_provider_aws():
    assert _infer_provider("aws_s3_bucket") == Provider.AWS


def test_infer_provider_azure():
    assert _infer_provider("azurerm_storage_account") == Provider.AZURE


def test_infer_provider_gcp():
    assert _infer_provider("google_storage_bucket") == Provider.GCP


def test_infer_provider_unknown():
    assert _infer_provider("random_resource") == Provider.UNKNOWN


# ── _infer_change_type ────────────────────────────────────────────────────────

def test_change_type_security():
    assert _infer_change_type("block_public_acls") == ChangeType.SECURITY


def test_change_type_network():
    assert _infer_change_type("ingress_cidr_blocks") == ChangeType.NETWORK


def test_change_type_iam():
    assert _infer_change_type("iam_policy_arn") == ChangeType.IAM


def test_change_type_encryption():
    assert _infer_change_type("kms_key_id") == ChangeType.ENCRYPTION


def test_change_type_logging():
    assert _infer_change_type("enable_logging") == ChangeType.LOGGING


def test_change_type_scaling():
    assert _infer_change_type("instance_type") == ChangeType.SCALING


def test_change_type_unknown():
    assert _infer_change_type("some_random_field") == ChangeType.UNKNOWN


# ── TFConfigParser ────────────────────────────────────────────────────────────

class TestTFConfigParser:
    def test_parse_file_returns_resources(self, tmp_path: Path):
        tf_file = tmp_path / "main.tf"
        tf_file.write_text(SAMPLE_TF)
        parser = TFConfigParser()
        resources = parser.parse_file(tf_file)
        assert len(resources) == 2

    def test_parse_file_correct_types(self, tmp_path: Path):
        tf_file = tmp_path / "main.tf"
        tf_file.write_text(SAMPLE_TF)
        parser = TFConfigParser()
        resources = parser.parse_file(tf_file)
        types = {r.resource_type for r in resources}
        assert "aws_s3_bucket" in types
        assert "aws_s3_bucket_public_access_block" in types

    def test_parse_file_correct_address(self, tmp_path: Path):
        tf_file = tmp_path / "main.tf"
        tf_file.write_text(SAMPLE_TF)
        parser = TFConfigParser()
        resources = parser.parse_file(tf_file)
        addresses = {r.address for r in resources}
        assert "aws_s3_bucket.logs" in addresses

    def test_parse_file_provider_inferred(self, tmp_path: Path):
        tf_file = tmp_path / "main.tf"
        tf_file.write_text(SAMPLE_TF)
        parser = TFConfigParser()
        resources = parser.parse_file(tf_file)
        for r in resources:
            assert r.provider == Provider.AWS

    def test_parse_directory(self, tmp_path: Path):
        (tmp_path / "s3.tf").write_text(SAMPLE_TF)
        (tmp_path / "ec2.tf").write_text(
            'resource "aws_instance" "web" { ami = "ami-123" instance_type = "t3.micro" }\n'
        )
        parser = TFConfigParser()
        resources = parser.parse_directory(tmp_path)
        assert len(resources) >= 3

    def test_parse_invalid_tf_returns_empty(self, tmp_path: Path):
        bad_file = tmp_path / "bad.tf"
        bad_file.write_text("this is not valid HCL {{{")
        parser = TFConfigParser()
        resources = parser.parse_file(bad_file)
        assert resources == []


# ── TFStateParser ─────────────────────────────────────────────────────────────

class TestTFStateParser:
    def test_parse_string_returns_resources(self):
        parser = TFStateParser()
        resources = parser.parse_string(json.dumps(SAMPLE_STATE))
        assert len(resources) == 2

    def test_parse_string_correct_address(self):
        parser = TFStateParser()
        resources = parser.parse_string(json.dumps(SAMPLE_STATE))
        addresses = {r.address for r in resources}
        assert "aws_s3_bucket.logs" in addresses

    def test_parse_string_attributes_preserved(self):
        parser = TFStateParser()
        resources = parser.parse_string(json.dumps(SAMPLE_STATE))
        bucket = next(r for r in resources if r.resource_type == "aws_s3_bucket")
        assert bucket.attributes["bucket"] == "my-logs-bucket"

    def test_parse_file(self, tmp_path: Path):
        state_file = tmp_path / "terraform.tfstate"
        state_file.write_text(json.dumps(SAMPLE_STATE))
        parser = TFStateParser()
        resources = parser.parse_file(state_file)
        assert len(resources) == 2

    def test_parse_empty_state(self):
        parser = TFStateParser()
        resources = parser.parse_string(json.dumps({"version": 4, "resources": []}))
        assert resources == []

    def test_parse_invalid_json_returns_empty(self):
        parser = TFStateParser()
        resources = parser.parse_string("not json")
        assert resources == []


# ── TFPlanParser ──────────────────────────────────────────────────────────────

class TestTFPlanParser:
    def test_parse_string_extracts_changes(self):
        parser = TFPlanParser()
        content = "\n".join(SAMPLE_PLAN_LINES)
        changes = parser.parse_string(content)
        assert len(changes) == 1

    def test_parse_string_correct_address(self):
        parser = TFPlanParser()
        changes = parser.parse_string("\n".join(SAMPLE_PLAN_LINES))
        assert changes[0]["address"] == "aws_instance.web"

    def test_parse_string_before_after(self):
        parser = TFPlanParser()
        changes = parser.parse_string("\n".join(SAMPLE_PLAN_LINES))
        assert changes[0]["before"]["instance_type"] == "t3.medium"
        assert changes[0]["after"]["instance_type"] == "t3.xlarge"

    def test_parse_noop_excluded(self):
        noop_line = json.dumps(
            {
                "type": "resource_drift",
                "resource_drift": [
                    {
                        "address": "aws_s3_bucket.logs",
                        "type": "aws_s3_bucket",
                        "change": {
                            "actions": ["no-op"],
                            "before": {"bucket": "x"},
                            "after": {"bucket": "x"},
                        },
                    }
                ],
            }
        )
        parser = TFPlanParser()
        changes = parser.parse_string(noop_line)
        assert changes == []

    def test_parse_file(self, tmp_path: Path):
        plan_file = tmp_path / "plan.json"
        plan_file.write_text("\n".join(SAMPLE_PLAN_LINES))
        parser = TFPlanParser()
        changes = parser.parse_file(plan_file)
        assert len(changes) == 1


# ── DriftExtractor ────────────────────────────────────────────────────────────

class TestDriftExtractor:
    def _make_resource(
        self, rtype: str, rname: str, attrs: dict
    ) -> ParsedResource:
        return ParsedResource(
            resource_type=rtype,
            resource_name=rname,
            address=f"{rtype}.{rname}",
            attributes=attrs,
            provider=_infer_provider(rtype),
        )

    def test_detects_single_field_drift(self):
        declared = [
            self._make_resource(
                "aws_s3_bucket_public_access_block",
                "logs",
                {"block_public_acls": True, "block_public_policy": True},
            )
        ]
        live = [
            self._make_resource(
                "aws_s3_bucket_public_access_block",
                "logs",
                {"block_public_acls": False, "block_public_policy": True},
            )
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state(declared, live)
        assert len(events) == 1
        assert events[0].field == "block_public_acls"
        assert events[0].before is True
        assert events[0].after is False

    def test_no_drift_when_equal(self):
        resource = self._make_resource(
            "aws_s3_bucket", "logs", {"bucket": "my-bucket"}
        )
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state([resource], [resource])
        assert events == []

    def test_multiple_field_drifts(self):
        declared = [
            self._make_resource(
                "aws_instance",
                "web",
                {"instance_type": "t3.medium", "monitoring": True},
            )
        ]
        live = [
            self._make_resource(
                "aws_instance",
                "web",
                {"instance_type": "t3.xlarge", "monitoring": False},
            )
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state(declared, live)
        assert len(events) == 2

    def test_provider_set_on_event(self):
        declared = [
            self._make_resource("aws_s3_bucket", "b", {"versioning": True})
        ]
        live = [
            self._make_resource("aws_s3_bucket", "b", {"versioning": False})
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state(declared, live)
        assert events[0].provider == Provider.AWS

    def test_missing_live_resource_skipped(self):
        declared = [
            self._make_resource("aws_s3_bucket", "new_bucket", {"bucket": "x"})
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state(declared, [])
        assert events == []

    def test_extract_from_plan(self):
        plan_changes = [
            {
                "address": "aws_instance.web",
                "resource_type": "aws_instance",
                "actions": ["update"],
                "before": {"instance_type": "t3.medium"},
                "after": {"instance_type": "t3.xlarge"},
                "provider": Provider.AWS,
            }
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_plan(plan_changes, environment="prod")
        assert len(events) == 1
        assert events[0].resource == "aws_instance.web"
        assert events[0].environment == "prod"
        assert events[0].change_type == ChangeType.SCALING

    def test_event_has_unique_ids(self):
        declared = [
            self._make_resource(
                "aws_instance", "web", {"instance_type": "t3.micro", "monitoring": True}
            )
        ]
        live = [
            self._make_resource(
                "aws_instance", "web", {"instance_type": "t3.large", "monitoring": False}
            )
        ]
        extractor = DriftExtractor()
        events = extractor.extract_from_config_and_state(declared, live)
        ids = [e.id for e in events]
        assert len(ids) == len(set(ids)), "Drift event IDs must be unique"
