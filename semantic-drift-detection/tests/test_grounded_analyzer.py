"""Tests for the Ollama-backed GroundedAnalyzer (deployment path for Approach C)."""

from __future__ import annotations

import asyncio
import json

from backend.drift_detection.models import Provider, TerraformDriftEvent
from backend.llm.grounded_analyzer import GroundedAnalyzer


def _event(original_block: str = "", drifted_block: str = "") -> TerraformDriftEvent:
    return TerraformDriftEvent(
        id="d1", resource="aws_s3_bucket.logs", resource_type="aws_s3_bucket",
        field="acl", before="private", after="public-read",
        provider=Provider.AWS, environment="prod",
        original_block=original_block, drifted_block=drifted_block,
    )


def _fixed_chat(payload: dict):
    def fn(model, messages, host, temperature=0.0):
        return json.dumps(payload)
    return fn


GOOD = {
    "severity": "High", "risk_score": 7.1, "reasoning": "Bucket is public.",
    "impact": ["Data exposure"], "remediation_summary": "Set acl=private",
    "policy_id": "kics:abcd1234", "cwe": "284", "confidence": 0.92,
}


# ── prompt format (must match training) ──────────────────────────────────────────

def test_messages_use_training_format():
    a = GroundedAnalyzer(chat_fn=_fixed_chat(GOOD))
    msgs = a._messages(_event(
        original_block='resource "aws_s3_bucket" "b" { acl = "private" }',
        drifted_block='resource "aws_s3_bucket" "b" { acl = "public-read" }',
    ))
    assert msgs[0]["role"] == "system" and "security analyst" in msgs[0]["content"].lower()
    user = msgs[1]["content"]
    assert "--- BEFORE ---" in user and "--- AFTER (current state) ---" in user
    assert "aws_s3_bucket" in user and 'acl = "public-read"' in user


def test_messages_synthesise_block_when_absent():
    a = GroundedAnalyzer(chat_fn=_fixed_chat(GOOD))
    user = a._messages(_event())[1]["content"]  # no raw HCL blocks
    assert "aws_s3_bucket" in user and "acl" in user  # synthesised from the field diff


# ── parsing / result ─────────────────────────────────────────────────────────────

def test_analyse_returns_full_result():
    a = GroundedAnalyzer(chat_fn=_fixed_chat(GOOD))
    res = asyncio.run(a.analyse(_event()))
    assert res.severity == "High"
    assert res.risk_score == 7.1
    assert res.policy_id == "kics:abcd1234" and res.cwe == "284"
    assert res.mode == "fine_tuned"
    assert res.confidence == 0.92


def test_risk_score_clamped():
    a = GroundedAnalyzer(chat_fn=_fixed_chat({**GOOD, "risk_score": 99}))
    assert asyncio.run(a.analyse(_event())).risk_score == 10.0


def test_unparseable_output_degrades_gracefully():
    a = GroundedAnalyzer(chat_fn=lambda *args: "sorry, no json here")
    res = asyncio.run(a.analyse(_event()))
    assert res.severity == "Medium" and res.risk_score == 0.0
    assert res.mode == "fine_tuned" and res.confidence == 0.1


def test_chat_exception_degrades_gracefully():
    def boom(*args):
        raise RuntimeError("ollama down")
    res = asyncio.run(GroundedAnalyzer(chat_fn=boom).analyse(_event()))
    assert res.severity == "Medium" and res.raw_response == ""


def test_analyse_batch():
    a = GroundedAnalyzer(chat_fn=_fixed_chat(GOOD))
    out = asyncio.run(a.analyse_batch([_event(), _event()]))
    assert len(out) == 2 and all(r.severity == "High" for r in out)
