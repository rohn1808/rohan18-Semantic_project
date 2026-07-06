"""Tests for the grounded, leakage-free drift dataset builder."""

from __future__ import annotations

import json
from pathlib import Path

from backend.datasets.grounded_builder import (
    _cosmetic_mutate,
    _output_json,
    build_examples,
    cap_low,
    compute_stats,
    scrub_leakage,
    split_by_policy,
)
from backend.datasets.grounded_models import DriftDirection, GroundedDriftExample
from backend.drift_detection.models import Provider, Severity


def _write_kb(tmp_path: Path, policies: list[dict]) -> Path:
    records = []
    for i, p in enumerate(policies):
        d = tmp_path / f"pol{i}"
        d.mkdir()
        pos, neg = [], []
        for j, c in enumerate(p["pos"]):
            fp = d / f"positive{j}.tf"; fp.write_text(c); pos.append(str(fp.relative_to(tmp_path)))
        for j, c in enumerate(p["neg"]):
            fp = d / f"negative{j}.tf"; fp.write_text(c); neg.append(str(fp.relative_to(tmp_path)))
        records.append({
            "source": "kics", "policy_uid": p["uid"], "source_id": p["uid"],
            "severity": p["severity"], "risk_score": p["risk"], "provider": "aws",
            "resource_types": p.get("rt", ["aws_s3_bucket"]), "description": "desc",
            "remediation": "fix it", "cwe": "111", "category": "cat", "title": "T",
            "reference_url": "", "example_violating": pos, "example_compliant": neg,
        })
    kb = tmp_path / "kb.json"
    kb.write_text(json.dumps({"records": records}))
    return kb


def _mk(uid: str, severity: str, risk: float, n: int = 2) -> dict:
    return {
        "uid": uid, "severity": severity, "risk": risk,
        "pos": [f'resource "aws_s3_bucket" "{uid}_pos{k}" {{ acl = "public-read" }}' for k in range(n)],
        "neg": [f'resource "aws_s3_bucket" "{uid}_neg{k}" {{ acl = "private" }}' for k in range(n)],
    }


# ── cosmetic mutation ────────────────────────────────────────────────────────────

def test_cosmetic_mutate_changes_but_stays_neutral():
    hcl = 'resource "aws_s3_bucket" "b" { acl = "private" }'
    out = _cosmetic_mutate(hcl)
    assert out != hcl
    assert "resource" in out and "aws_s3_bucket" in out


# ── output JSON ──────────────────────────────────────────────────────────────────

def test_output_json_introduce():
    policy = {"title": "T", "description": "d", "remediation": "r", "policy_uid": "kics:1", "cwe": "5"}
    out = json.loads(_output_json(DriftDirection.INTRODUCE, Severity.HIGH, 7.1, policy))
    assert out["severity"] == "High" and out["risk_score"] == 7.1
    assert out["policy_id"] == "kics:1" and out["cwe"] == "5"
    assert set(out) >= {"severity", "risk_score", "reasoning", "impact", "remediation_summary", "confidence"}


def test_output_json_remediate_is_safe():
    out = json.loads(_output_json(DriftDirection.REMEDIATE, Severity.LOW, 0.0, {"title": "T"}))
    assert out["severity"] == "Low" and out["risk_score"] == 0.0


# ── build_examples ───────────────────────────────────────────────────────────────

def test_build_examples_directions_and_labels(tmp_path: Path):
    kb = _write_kb(tmp_path, [_mk("kics:aaaa", "High", 7.1)])
    ex = build_examples(kb, tmp_path, n_introduce=2, n_remediate=1, n_benign=1)
    by_dir = {d: [e for e in ex if e.direction.value == d] for d in ("introduce", "remediate", "benign")}
    assert len(by_dir["introduce"]) == 2
    assert len(by_dir["remediate"]) == 1
    assert len(by_dir["benign"]) == 1
    # introduce inherits policy severity/risk; safe directions are Low/0
    intro = by_dir["introduce"][0]
    assert intro.severity == Severity.HIGH and intro.risk_score == 7.1
    assert intro.resource_type == "aws_s3_bucket" and intro.provider == Provider.AWS
    assert by_dir["remediate"][0].severity == Severity.LOW and by_dir["remediate"][0].risk_score == 0.0
    assert by_dir["benign"][0].risk_score == 0.5


def test_build_examples_skips_policy_without_both_examples(tmp_path: Path):
    p = _mk("kics:bbbb", "Medium", 5.0)
    p["neg"] = []  # no compliant example → cannot form a pair
    kb = _write_kb(tmp_path, [p])
    assert build_examples(kb, tmp_path) == []


# ── split + leakage ──────────────────────────────────────────────────────────────

def test_split_keeps_policies_disjoint(tmp_path: Path):
    pols = [_mk(f"kics:{c*4}", "High", 7.0) for c in "abcdefghij"]
    kb = _write_kb(tmp_path, pols)
    ex = split_by_policy(build_examples(kb, tmp_path), seed=1)
    by_split = {s: {e.policy_uid for e in ex if e.split == s} for s in ("train", "eval", "test")}
    assert by_split["train"].isdisjoint(by_split["test"])
    assert by_split["train"].isdisjoint(by_split["eval"])


def test_scrub_leakage_removes_shared_configs():
    def mk(_id, split, before, after):
        return GroundedDriftExample(
            id=_id, policy_uid="p", source_id="p", resource_type="aws_s3_bucket",
            direction=DriftDirection.INTRODUCE, before_config=before, after_config=after,
            severity=Severity.LOW, risk_score=0.0, split=split,
        )
    train = mk("1", "train", "trB", "trA")
    test_leak = mk("2", "test", "leakB", "trA")   # shares 'trA' with a train config
    test_ok = mk("3", "test", "okB", "okA")        # fully distinct
    kept, dropped = scrub_leakage([train, test_leak, test_ok])
    assert dropped == 1
    assert test_leak not in kept and test_ok in kept


def test_cap_low_downsamples_low():
    def mk(i, sev):
        return GroundedDriftExample(id=str(i), policy_uid=f"p{i}", source_id="s",
                                    resource_type="aws_s3_bucket", direction=DriftDirection.INTRODUCE,
                                    before_config=f"b{i}", after_config=f"a{i}", severity=sev,
                                    risk_score=0.0 if sev == Severity.LOW else 7.0, split="train")
    ex = [mk(i, Severity.LOW) for i in range(90)] + [mk(100 + i, Severity.HIGH) for i in range(10)]
    capped = cap_low(ex, max_low_fraction=0.5, seed=0)
    lows = [e for e in capped if e.severity == Severity.LOW]
    assert len(lows) == 10  # 0.5/(1-0.5) * 10 non-low = 10


def test_compute_stats_reports_zero_leakage_after_pipeline(tmp_path: Path):
    pols = [_mk(f"kics:{c*4}", "High", 7.0) for c in "abcdefghij"]
    ex = split_by_policy(build_examples(_write_kb(tmp_path, pols), tmp_path), seed=2)
    ex, _ = scrub_leakage(ex)
    stats = compute_stats(ex)
    assert stats["leakage_train_test_shared_configs"] == 0
