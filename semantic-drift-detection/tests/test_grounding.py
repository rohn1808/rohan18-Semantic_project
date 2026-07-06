"""Tests for the grounding / label-authority KB builder (backend.grounding)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.drift_detection.models import Provider, Severity
from backend.grounding.build_kb import (
    _parse_rego_metadata,
    build_kb,
    parse_checkov,
    parse_kics,
    parse_tfsec,
    write_json,
    write_resource_index,
)
from backend.grounding.models import (
    GroundingKB,
    PolicyRecord,
    PolicySource,
    normalize_severity,
)


# ── Severity normalization ───────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "raw,expected",
    [
        ("CRITICAL", Severity.CRITICAL),
        ("high", Severity.HIGH),
        (" Medium ", Severity.MEDIUM),
        ("LOW", Severity.LOW),
        ("INFO", Severity.LOW),      # project has no INFO → folded to Low
        ("TRACE", Severity.LOW),
        ("", None),
        (None, None),
        ("bogus", None),
    ],
)
def test_normalize_severity(raw, expected):
    assert normalize_severity(raw) == expected


# ── Model aggregations ───────────────────────────────────────────────────────────

def _rec(**kw) -> PolicyRecord:
    base = dict(policy_uid="x:1", source=PolicySource.KICS, source_id="1", title="t")
    base.update(kw)
    return PolicyRecord(**base)


def test_kb_aggregations_and_resource_index():
    kb = GroundingKB(
        providers=["aws"],
        records=[
            _rec(policy_uid="kics:a", severity=Severity.HIGH, resource_types=["aws_s3_bucket"]),
            _rec(policy_uid="checkov:b", source=PolicySource.CHECKOV, severity=None,
                 resource_types=["aws_s3_bucket", "aws_iam_role"]),
            _rec(policy_uid="tfsec:c", source=PolicySource.TFSEC, severity=Severity.HIGH),
        ],
    )
    assert kb.by_severity() == {"High": 2, "Unlabelled": 1}
    assert kb.by_source() == {"kics": 1, "checkov": 1, "tfsec": 1}
    assert kb.severity_labelled_count() == 2
    idx = kb.resource_index()
    assert len(idx["aws_s3_bucket"]) == 2
    assert idx["aws_iam_role"][0]["policy_uid"] == "checkov:b"


# ── KICS parser ──────────────────────────────────────────────────────────────────

def test_parse_kics(tmp_path: Path):
    qdir = tmp_path / "kics/assets/queries/terraform/aws/s3_public"
    (qdir / "test").mkdir(parents=True)
    (qdir / "metadata.json").write_text(json.dumps({
        "id": "abcd1234-ef56", "queryName": "S3 Public Access", "severity": "HIGH",
        "category": "Insecure Configurations", "descriptionText": "S3 must not be public",
        "descriptionUrl": "http://docs", "cloudProvider": "aws", "cwe": "668", "riskScore": "7.5",
    }))
    (qdir / "test/positive1.tf").write_text('resource "aws_s3_bucket" "b" { acl = "public-read" }')
    (qdir / "test/negative1.tf").write_text('resource "aws_s3_bucket" "b" { acl = "private" }')

    recs = parse_kics(tmp_path / "kics", "aws", tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.source == PolicySource.KICS
    assert r.source_id == "abcd1234-ef56"
    assert r.policy_uid == "kics:abcd1234"
    assert r.severity == Severity.HIGH
    assert r.provider == Provider.AWS
    assert r.resource_types == ["aws_s3_bucket"]
    assert r.cwe == "668" and r.risk_score == 7.5
    assert len(r.example_violating) == 1 and len(r.example_compliant) == 1


# ── Checkov parser (no severity, coverage only) ──────────────────────────────────

def test_parse_checkov(tmp_path: Path):
    cdir = tmp_path / "checkov/checkov/terraform/checks/resource/aws"
    cdir.mkdir(parents=True)
    (cdir / "S3Encryption.py").write_text(
        'from checkov.terraform.checks.resource.base_resource_value_check import BaseResourceValueCheck\n'
        'from checkov.common.models.enums import CheckCategories\n\n'
        'class S3Encryption(BaseResourceValueCheck):\n'
        '    def __init__(self):\n'
        '        """Ensure S3 buckets are encrypted at rest."""\n'
        '        name = "Ensure S3 bucket has encryption enabled"\n'
        '        id = "CKV_AWS_999"\n'
        "        supported_resources = ['aws_s3_bucket']\n"
        '        categories = [CheckCategories.ENCRYPTION]\n'
        '        super().__init__(name=name, id=id, categories=categories, supported_resources=supported_resources)\n'
    )
    recs = parse_checkov(tmp_path / "checkov", "aws", tmp_path)
    assert len(recs) == 1
    r = recs[0]
    assert r.source_id == "CKV_AWS_999"
    assert r.severity is None            # Checkov OSS has no severity
    assert r.title == "Ensure S3 bucket has encryption enabled"
    assert r.resource_types == ["aws_s3_bucket"]
    assert "ENCRYPTION" in r.category
    assert "encrypted at rest" in r.description


# ── tfsec / Trivy Rego parser ────────────────────────────────────────────────────

_REGO = """# METADATA
# title: Test bucket encryption
# description: Buckets should be encrypted
# related_resources:
#   - https://example.com/docs
# custom:
#   id: AWS-9999
#   aliases:
#     - AVD-AWS-9999
#   provider: aws
#   service: s3
#   severity: CRITICAL
#   recommended_action: Enable server-side encryption
package builtin.aws.s3.aws9999

deny contains res if { true }
"""


def test_parse_rego_metadata():
    meta = _parse_rego_metadata(_REGO)
    assert meta["title"] == "Test bucket encryption"
    assert meta["custom"]["severity"] == "CRITICAL"
    assert meta["custom"]["recommended_action"] == "Enable server-side encryption"
    assert meta["related_resources"] == ["https://example.com/docs"]


def test_parse_tfsec(tmp_path: Path):
    rdir = tmp_path / "trivy-checks/checks/cloud/aws/s3"
    rdir.mkdir(parents=True)
    (rdir / "encryption.rego").write_text(_REGO)
    (rdir / "encryption_test.rego").write_text(_REGO)  # must be ignored

    recs = parse_tfsec(tmp_path / "trivy-checks", "aws", tmp_path)
    assert len(recs) == 1                 # _test.rego skipped
    r = recs[0]
    assert r.source == PolicySource.TFSEC
    assert r.source_id == "AVD-AWS-9999"  # prefers the AVD alias
    assert r.severity == Severity.CRITICAL
    assert r.remediation == "Enable server-side encryption"
    assert r.reference_url == "https://example.com/docs"
    assert r.category == "s3"


# ── End-to-end build + writers ───────────────────────────────────────────────────

def _seed_all_sources(tmp_path: Path) -> None:
    qdir = tmp_path / "kics/assets/queries/terraform/aws/q"
    (qdir / "test").mkdir(parents=True)
    (qdir / "metadata.json").write_text(json.dumps({
        "id": "1111aaaa", "queryName": "Q", "severity": "MEDIUM", "cloudProvider": "aws",
    }))
    (qdir / "test/positive1.tf").write_text('resource "aws_instance" "i" {}')
    cdir = tmp_path / "checkov/checkov/terraform/checks/resource/aws"
    cdir.mkdir(parents=True)
    (cdir / "C.py").write_text(
        'class C:\n    def __init__(self):\n        name = "C check"\n        id = "CKV_AWS_1"\n'
        "        supported_resources = ['aws_instance']\n"
    )
    rdir = tmp_path / "trivy-checks/checks/cloud/aws/ec2"
    rdir.mkdir(parents=True)
    (rdir / "e.rego").write_text(_REGO)


def test_build_kb_and_writers(tmp_path: Path):
    _seed_all_sources(tmp_path)
    kb = build_kb(tmp_path, "aws", tmp_path)
    assert kb.by_source() == {"kics": 1, "checkov": 1, "tfsec": 1}
    assert kb.severity_labelled_count() == 2   # kics + tfsec

    out = tmp_path / "kb"
    out.mkdir()
    json_path = write_json(kb, out)
    idx_path = write_resource_index(kb, out)

    loaded = json.loads(json_path.read_text())
    assert len(loaded["records"]) == 3
    idx = json.loads(idx_path.read_text())
    assert "aws_instance" in idx
