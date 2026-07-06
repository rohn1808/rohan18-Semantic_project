"""Tests for the Approach A (rule-based) evaluation on grounded config diffs."""

from __future__ import annotations

import json
from pathlib import Path

from backend.drift_detection.rule_engine import RuleEngine
from backend.evaluation.approach_a import diff_attributes, evaluate, predict


def test_diff_attributes_finds_changed_value():
    before = 'resource "aws_s3_bucket" "b" {\n  acl = "private"\n}'
    after = 'resource "aws_s3_bucket" "b" {\n  acl = "public-read"\n}'
    changed = diff_attributes(before, after)
    assert ("acl", "private", "public-read") in changed


def test_diff_attributes_coerces_bools():
    changed = diff_attributes("x = true", "x = false")
    assert changed == [("x", True, False)]


def test_predict_fires_on_known_rule():
    engine = RuleEngine()
    record = {
        "resource_type": "aws_s3_bucket_public_access_block",
        "before_config": 'resource "aws_s3_bucket_public_access_block" "b" {\n  block_public_acls = true\n}',
        "after_config": 'resource "aws_s3_bucket_public_access_block" "b" {\n  block_public_acls = false\n}',
    }
    severity, fired, _ = predict(record, engine)
    assert fired is True
    assert severity == "Critical"  # S3 public-access-block disabled


def test_predict_defaults_low_when_no_rule():
    engine = RuleEngine()
    record = {
        "resource_type": "aws_lambda_function",
        "before_config": 'resource "aws_lambda_function" "f" {\n  description = "old"\n}',
        "after_config": 'resource "aws_lambda_function" "f" {\n  description = "new"\n}',
    }
    severity, fired, _ = predict(record, engine)
    assert fired is False and severity == "Low"


def test_evaluate_returns_metrics_and_coverage(tmp_path: Path):
    rows = [
        {"resource_type": "aws_s3_bucket_public_access_block", "severity": "Critical",
         "before_config": 'x "b" { block_public_acls = true }',
         "after_config": 'x "b" { block_public_acls = false }'},
        {"resource_type": "aws_lambda_function", "severity": "Low",
         "before_config": 'x "f" { description = "a" }',
         "after_config": 'x "f" { description = "b" }'},
    ]
    ds = tmp_path / "test.jsonl"
    ds.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    metrics, coverage = evaluate(ds)
    assert metrics.n_samples == 2
    assert 0.0 <= coverage <= 1.0
