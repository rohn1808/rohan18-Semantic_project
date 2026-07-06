"""Tests for the local Ollama evaluation script (injected chat fn, no server needed)."""

from __future__ import annotations

import json
from pathlib import Path

from backend.evaluation.ollama_eval import _safe_float, evaluate


def _write_ds(tmp_path: Path, rows: list[dict]) -> Path:
    p = tmp_path / "test.chat.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return p


def _ex(sev: str, risk: float) -> dict:
    return {
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": json.dumps({"severity": sev, "risk_score": risk})},
        ]
    }


def test_evaluate_computes_metrics(tmp_path: Path):
    ds = _write_ds(tmp_path, [_ex("High", 7.1), _ex("Low", 0.0), _ex("Critical", 9.0)])
    def fake(model, messages, host):  # noqa: ARG001
        return '{"severity":"High","risk_score":7.0,"confidence":0.8}'
    metrics, risk = evaluate("m", ds, chat_fn=fake)
    assert metrics.n_samples == 3
    assert metrics.approach == "fine_tuned"
    assert 0.0 <= metrics.macro_f1 <= 1.0
    assert len(risk) == 3


def test_evaluate_maps_invalid_severity_to_medium(tmp_path: Path):
    ds = _write_ds(tmp_path, [_ex("High", 7.1)])
    def fake(model, messages, host):  # noqa: ARG001
        return '{"severity":"BOGUS","risk_score":5}'
    metrics, _ = evaluate("m", ds, chat_fn=fake)
    # one sample, invalid predicted label folded to Medium (mismatch vs High) → runs cleanly
    assert metrics.n_samples == 1
    assert metrics.macro_f1 == 0.0


def test_evaluate_handles_unparseable_output(tmp_path: Path):
    ds = _write_ds(tmp_path, [_ex("High", 7.1)])
    def fake(model, messages, host):  # noqa: ARG001
        return "not json at all"
    metrics, risk = evaluate("m", ds, chat_fn=fake)
    assert metrics.n_samples == 1
    assert risk == []


def test_evaluate_survives_call_failure(tmp_path: Path):
    ds = _write_ds(tmp_path, [_ex("High", 7.1)])
    def boom(model, messages, host):  # noqa: ARG001
        raise ConnectionError("ollama down")
    metrics, risk = evaluate("m", ds, chat_fn=boom)
    assert metrics.n_samples == 1  # graceful: one prediction (folded to Medium), no crash


def test_safe_float():
    assert _safe_float("3.5", 0.0) == 3.5
    assert _safe_float(None, 0.5) == 0.5
    assert _safe_float("nope", 0.1) == 0.1
