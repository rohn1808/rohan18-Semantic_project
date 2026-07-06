"""Tests for the corpus-scan augmentation builder."""

from __future__ import annotations

import json
from pathlib import Path

from backend.datasets.corpus_augment import (
    _split_for_new_policy,
    build_augmented,
    extract_block,
    load_base_split,
)
from backend.datasets.grounded_models import DriftDirection, GroundedDriftExample
from backend.drift_detection.models import Severity


def test_extract_block_gets_enclosing_resource(tmp_path: Path):
    (tmp_path / "main.tf").write_text(
        'variable "x" {}\n\n'
        'resource "aws_s3_bucket" "b" {\n'
        '  acl  = "public-read"\n'
        '  tags = {}\n'
        '}\n\n'
        'output "o" { value = 1 }\n'
    )
    block = extract_block(tmp_path, "main.tf", 4)  # line 4 = the acl line
    assert 'resource "aws_s3_bucket" "b"' in block
    assert 'acl  = "public-read"' in block
    assert 'variable "x"' not in block and 'output "o"' not in block


def test_extract_block_fallback_window(tmp_path: Path):
    (tmp_path / "vars.tf").write_text("\n".join(f'v{i} = "{i}"' for i in range(40)))
    block = extract_block(tmp_path, "vars.tf", 20)
    assert block is not None and 'v20' in block


def test_extract_block_missing_file(tmp_path: Path):
    assert extract_block(tmp_path, "nope.tf", 1) is None


def test_split_for_new_policy_is_deterministic_and_valid():
    s = _split_for_new_policy("kics:xyz")
    assert s in ("train", "eval", "test")
    assert _split_for_new_policy("kics:xyz") == s


def test_load_base_split(tmp_path: Path):
    ex = GroundedDriftExample(
        id="1", policy_uid="kics:p", source_id="p", resource_type="aws_s3_bucket",
        direction=DriftDirection.INTRODUCE, before_config="b", after_config="a",
        severity=Severity.HIGH, risk_score=7.0,
    )
    (tmp_path / "test.jsonl").write_text(ex.model_dump_json() + "\n")
    (tmp_path / "train.jsonl").write_text("")
    (tmp_path / "eval.jsonl").write_text("")
    examples, pol_split = load_base_split(tmp_path)
    assert len(examples) == 1
    assert pol_split["kics:p"] == "test"  # split inferred from filename


def test_build_augmented_from_real_finding(tmp_path: Path):
    repo = tmp_path
    (repo / "fixtures").mkdir()
    (repo / "fixtures" / "negative1.tf").write_text('resource "aws_s3_bucket" "ok" {\n  acl = "private"\n}')
    (repo / "datasource" / "repoA").mkdir(parents=True)
    (repo / "datasource" / "repoA" / "main.tf").write_text(
        'resource "aws_s3_bucket" "bad" {\n  acl = "public-read"\n}\n'
    )
    qid = "abcd1234-0000-0000"
    kb = {"records": [{
        "source": "kics", "policy_uid": "kics:abcd1234", "source_id": qid,
        "severity": "High", "risk_score": 7.1, "resource_types": ["aws_s3_bucket"],
        "description": "d", "remediation": "r", "cwe": "5", "category": "c", "title": "T",
        "reference_url": "", "example_violating": [], "example_compliant": ["fixtures/negative1.tf"],
    }]}
    (repo / "kb.json").write_text(json.dumps(kb))
    scan = {"queries": [{
        "query_id": qid, "severity": "High", "risk_score": 7.1,
        "files": [{"file_name": "datasource/repoA/main.tf", "line": 2,
                   "resource_type": "aws_s3_bucket", "resource_name": "bad"}],
    }]}
    (repo / "scan.json").write_text(json.dumps(scan))

    aug = build_augmented(repo / "scan.json", repo / "kb.json", repo, pol_split={"kics:abcd1234": "train"})
    assert len(aug) == 1
    e = aug[0]
    assert e.origin == "corpus_scan"
    assert e.severity == Severity.HIGH and e.risk_score == 7.1
    assert e.split == "train" and e.direction == DriftDirection.INTRODUCE
    assert "public-read" in e.after_config and "private" in e.before_config
    assert e.resource_type == "aws_s3_bucket"


def test_build_augmented_skips_unknown_policy(tmp_path: Path):
    (tmp_path / "kb.json").write_text(json.dumps({"records": []}))
    scan = {"queries": [{"query_id": "unknown", "severity": "High",
                         "files": [{"file_name": "x.tf", "line": 1}]}]}
    (tmp_path / "scan.json").write_text(json.dumps(scan))
    assert build_augmented(tmp_path / "scan.json", tmp_path / "kb.json", tmp_path, {}) == []
