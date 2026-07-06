"""Tests for the qualitative report-examples generator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.evaluation.report_examples import (
    build_report,
    load_examples,
    render_latex,
    render_markdown,
    run_example,
    select_examples,
)


def _rec(i: int, sev: str, risk: float, rt: str, direction: str = "introduce") -> dict:
    return {
        "id": f"gd_{i:05d}", "policy_uid": f"kics:{i:08d}", "source_id": f"src{i}",
        "provider": "aws", "resource_type": rt, "direction": direction,
        "before_config": f'resource "{rt}" "b" {{ secure = true }}',
        "after_config": f'resource "{rt}" "b" {{ secure = false }}',
        "severity": sev, "risk_score": risk, "cwe": "311", "category": "c",
        "title": f"{rt} misconfig", "rationale": "why", "remediation": "fix",
        "reference_url": "", "origin": "kics_fixture", "split": "test",
    }


def _dataset(tmp_path: Path, records: list[dict]) -> Path:
    p = tmp_path / "test.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return p


def _good_chat(record: dict):
    """A chat_fn that returns a correct prediction for a specific record."""
    def fn(model, messages, host):
        return json.dumps({
            "severity": record["severity"], "risk_score": record["risk_score"] + 0.2,
            "reasoning": "grounded reason", "impact": ["x"], "remediation_summary": "do y",
            "policy_id": record["policy_uid"], "cwe": record["cwe"], "confidence": 0.9,
        })
    return fn


# ── loading / selection ──────────────────────────────────────────────────────────

def test_load_rejects_chat_format(tmp_path: Path):
    p = tmp_path / "test.chat.jsonl"
    p.write_text(json.dumps({"messages": [{"role": "user", "content": "x"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical test.jsonl"):
        load_examples(p)


def test_select_is_severity_diverse_and_capped():
    recs = ([_rec(i, "Critical", 9.0, f"aws_a{i}") for i in range(5)]
            + [_rec(i + 10, "High", 7.0, f"aws_b{i}") for i in range(5)]
            + [_rec(i + 20, "Medium", 5.0, f"aws_c{i}") for i in range(5)]
            + [_rec(i + 30, "Low", 1.0, f"aws_d{i}", "remediate") for i in range(5)])
    chosen = select_examples(recs, n=8, seed=1)
    assert len(chosen) == 8
    assert len({c["severity"] for c in chosen}) == 4  # all severities represented
    assert len({c["resource_type"] for c in chosen}) == 8  # resource diversity


def test_select_deterministic():
    recs = [_rec(i, "High", 7.0, f"aws_x{i}") for i in range(20)]
    assert [c["id"] for c in select_examples(recs, 5, seed=42)] == \
           [c["id"] for c in select_examples(recs, 5, seed=42)]


# ── model query ──────────────────────────────────────────────────────────────────

def test_run_example_correct_prediction():
    rec = _rec(1, "High", 7.0, "aws_s3_bucket")
    res = run_example("m", rec, "host", _good_chat(rec))
    assert res["severity_match"] is True
    assert res["pred_severity"] == "High"
    assert res["risk_abs_err"] == pytest.approx(0.2, abs=1e-6)


def test_run_example_handles_unparseable_output():
    rec = _rec(1, "Critical", 9.0, "aws_kms_key")
    res = run_example("m", rec, "host", lambda *a: "the model rambled, no json here")
    assert res["pred_severity"] is None
    assert res["severity_match"] is False
    assert res["pred_risk"] is None and res["risk_abs_err"] is None


def test_run_example_survives_chat_exception():
    rec = _rec(1, "Low", 1.0, "aws_iam_role", "remediate")
    def boom(*a):
        raise RuntimeError("ollama down")
    res = run_example("m", rec, "host", boom)
    assert res["pred_severity"] is None and res["raw"] == ""


# ── rendering ────────────────────────────────────────────────────────────────────

def test_render_markdown_has_sections():
    rec = _rec(1, "High", 7.0, "aws_s3_bucket")
    md = render_markdown([run_example("m", rec, "h", _good_chat(rec))], "semantic-drift", "test.jsonl")
    assert "## Summary" in md and "## Worked examples" in md
    assert "```hcl" in md and "aws_s3_bucket" in md


def test_render_latex_is_valid_table():
    rec = _rec(1, "Medium", 5.0, "aws_alb")
    tex = render_latex([run_example("m", rec, "h", _good_chat(rec))], "semantic-drift")
    assert "\\begin{tabular}" in tex and "\\toprule" in tex and "\\end{table}" in tex


def test_build_report_writes_all_artifacts(tmp_path: Path):
    recs = [_rec(i, "High", 7.0, f"aws_r{i}") for i in range(6)]
    ds = _dataset(tmp_path, recs)
    out = tmp_path / "report"
    paths = build_report("m", ds, out, n=4, chat_fn=_good_chat(recs[0]))
    for key in ("markdown", "latex", "json"):
        assert paths[key].exists()
    data = json.loads(paths["json"].read_text())
    assert len(data) == 4
