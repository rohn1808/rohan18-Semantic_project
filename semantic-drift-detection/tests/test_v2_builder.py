"""Tests for the v2 (style-augmented, Critical-upweighted) training-set builder."""

from __future__ import annotations

import json
import random
from pathlib import Path

from backend.datasets.v2_builder import (
    build_v2,
    render_assistant,
    rename_labels,
    shuffle_attributes,
    style_variant,
)

HCL = '''resource "aws_s3_bucket" "positive1" {
  bucket = "my-bucket"
  acl    = "public-read"
  tags = {
    Env = "prod"
  }
}'''


# ── transforms ────────────────────────────────────────────────────────────────────

def test_rename_labels_changes_label_not_type():
    out = rename_labels(HCL, random.Random(1))
    assert '"aws_s3_bucket"' in out
    assert '"positive1"' not in out
    assert out.count("resource") == HCL.count("resource")


def test_shuffle_preserves_all_lines():
    out = shuffle_attributes(HCL, random.Random(2))
    assert sorted(out.splitlines()) == sorted(HCL.splitlines())
    assert out.count("{") == HCL.count("{") and out.count("}") == HCL.count("}")


def test_shuffle_leaves_heredocs_alone():
    hcl = 'resource "aws_sqs_queue" "q" {\n  policy = <<POLICY\n{"a": 1,\n "b": 2}\nPOLICY\n  name = "x"\n}'
    out = shuffle_attributes(hcl, random.Random(3))
    assert '{"a": 1,' in out and '"b": 2}' in out  # heredoc body untouched
    assert out.splitlines()[2] == '{"a": 1,'       # and in original order


def test_style_variant_renames_consistently_across_pair():
    before, after = style_variant(HCL, HCL.replace("public-read", "private"), seed=7)
    import re
    b_name = re.search(r'"aws_s3_bucket"\s+"([^"]+)"', before).group(1)
    a_name = re.search(r'"aws_s3_bucket"\s+"([^"]+)"', after).group(1)
    assert b_name == a_name != "positive1"


# ── assistant rendering ───────────────────────────────────────────────────────────

def _rec(direction: str, severity: str = "High") -> dict:
    return {"severity": severity, "risk_score": 7.1, "title": "T", "rationale": "R.",
            "remediation": "Fix.", "policy_uid": "kics:1", "cwe": "311", "direction": direction}


def test_render_assistant_valid_json_all_directions():
    for d in ("introduce", "remediate", "benign"):
        out = json.loads(render_assistant(_rec(d), random.Random(0)))
        assert {"severity", "risk_score", "reasoning", "remediation_summary", "policy_id", "cwe"} <= set(out)


def test_render_assistant_has_variety():
    outs = {json.loads(render_assistant(_rec("introduce"), random.Random(i)))["reasoning"] for i in range(12)}
    assert len(outs) >= 3


# ── end-to-end build ──────────────────────────────────────────────────────────────

def _write_split(d: Path, split: str, records: list[dict]) -> None:
    (d / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    chats = [{"messages": [{"role": "system", "content": "s"},
                           {"role": "user", "content": f"u-{split}-{r['id']}"},
                           {"role": "assistant", "content": "{}"}]} for r in records]
    (d / f"{split}.chat.jsonl").write_text("\n".join(json.dumps(c) for c in chats), encoding="utf-8")


def _base_record(i: int, severity: str) -> dict:
    return {"id": f"gd_{i:05d}", "policy_uid": f"kics:{i}", "source_id": str(i), "provider": "aws",
            "resource_type": "aws_s3_bucket", "direction": "introduce",
            "before_config": HCL.replace("public-read", "private"), "after_config": HCL,
            "severity": severity, "risk_score": 7.0, "cwe": "1", "category": "c", "title": "T",
            "rationale": "R", "remediation": "F", "reference_url": "", "origin": "kics_fixture",
            "split": "train"}


def test_build_v2_upweights_critical_and_keeps_evaltest(tmp_path: Path):
    base = tmp_path / "base"; base.mkdir()
    _write_split(base, "train", [_base_record(1, "High"), _base_record(2, "Critical")])
    _write_split(base, "eval", [_base_record(3, "Low")])
    _write_split(base, "test", [_base_record(4, "Low")])
    out = tmp_path / "v2"

    stats = build_v2(base, out, seed=0)
    # High: 1×(1+2 variants)=3 ; Critical: 4×(1+2)=12 → 15 total
    assert stats["train_v2"] == 15
    assert stats["train_severity"]["Critical"] == 12
    assert stats["leak_train_vs_evaltest_prompts"] == 0
    # eval/test byte-identical passthrough
    for split in ("eval", "test"):
        for sfx in (".jsonl", ".chat.jsonl"):
            assert (out / f"{split}{sfx}").read_text() == (base / f"{split}{sfx}").read_text()
