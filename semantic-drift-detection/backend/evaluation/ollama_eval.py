"""
Evaluate a local Ollama model on the grounded test set (Approach C, run locally).

Talks to the Ollama HTTP API (default http://localhost:11434), runs the fine-tuned
model over the policy-disjoint test split, and reports the same MetricsSnapshot used
by the benchmark framework — plus the 0–10 risk-score MAE.

Usage
-----
    ollama create semantic-drift -f deploy/ollama/Modelfile
    python -m backend.evaluation.ollama_eval --model semantic-drift \
        --dataset data/grounded_dataset/test.chat.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Callable

from backend.evaluation.metrics import compute_metrics
from backend.evaluation.models import MetricsSnapshot, Prediction
from backend.llm.reasoning_engine import _extract_json
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_LABELS = ("Critical", "High", "Medium", "Low")


def ollama_chat(model: str, messages: list[dict], host: str, temperature: float = 0.0) -> str:
    """Call the Ollama /api/chat endpoint and return the assistant message content."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8"))["message"]["content"]


def evaluate(
    model: str,
    dataset_path: str | Path,
    host: str = "http://localhost:11434",
    limit: int | None = None,
    chat_fn: Callable[[str, list[dict], str], str] | None = None,
    approach: str = "fine_tuned",
) -> tuple[MetricsSnapshot, list[float]]:
    """Run the model over the test set; return severity metrics + risk absolute errors."""
    chat_fn = chat_fn or ollama_chat
    rows = [json.loads(line) for line in Path(dataset_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        rows = rows[:limit]

    predictions: list[Prediction] = []
    risk_abs_err: list[float] = []

    for i, ex in enumerate(rows):
        messages = ex["messages"]
        gold = json.loads(messages[2]["content"])
        t0 = time.monotonic()
        try:
            raw = chat_fn(model, messages[:2], host)
        except Exception as exc:  # noqa: BLE001 — evaluation must not abort on one failure
            logger.warning("ollama_call_failed", i=i, error=str(exc))
            raw = ""
        latency_ms = (time.monotonic() - t0) * 1000

        try:
            data = _extract_json(raw)
        except ValueError:
            data = {}

        pred_sev = data.get("severity")
        predictions.append(
            Prediction(
                sample_id=str(i),
                true_label=gold["severity"],
                predicted_label=pred_sev if pred_sev in _LABELS else "Medium",
                confidence=_safe_float(data.get("confidence"), 0.5),
                latency_ms=latency_ms,
                approach=approach,
            )
        )
        try:
            risk_abs_err.append(abs(float(data["risk_score"]) - float(gold["risk_score"])))
        except (KeyError, TypeError, ValueError):
            pass

    metrics = compute_metrics(predictions, approach=approach, split="test")
    return metrics, risk_abs_err


def _safe_float(v, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a local Ollama model on the grounded test set")
    parser.add_argument("--model", default="semantic-drift", help="Ollama model name")
    parser.add_argument("--dataset", default="data/grounded_dataset/test.chat.jsonl")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default=None, help="Optional path to save metrics as JSON")
    parser.add_argument("--approach", default="fine_tuned", choices=["zero_shot", "fine_tuned"],
                        help="Label for this run (B=zero_shot base model, C=fine_tuned)")
    args = parser.parse_args(argv)

    metrics, risk_err = evaluate(args.model, args.dataset, host=args.host, limit=args.limit, approach=args.approach)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.loads(metrics.model_dump_json())
        payload["model"] = args.model
        payload["dataset"] = str(args.dataset)
        payload["risk_mae"] = round(sum(risk_err) / len(risk_err), 3) if risk_err else None
        payload["risk_n"] = len(risk_err)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved metrics to {out_path}")

    print("\n" + "=" * 56)
    print(f"  Ollama eval [{args.approach}] — model: {args.model}")
    print("=" * 56)
    print(f"  Samples    : {metrics.n_samples}")
    print(f"  Macro-F1   : {metrics.macro_f1:.3f}")
    print(f"  Accuracy   : {metrics.accuracy:.3f}")
    print(f"  Precision  : {metrics.macro_precision:.3f}   Recall: {metrics.macro_recall:.3f}")
    print(f"  Avg latency: {metrics.avg_latency_ms:.0f} ms")
    if risk_err:
        print(f"  Risk MAE   : {sum(risk_err)/len(risk_err):.2f}  (0-10 scale, n={len(risk_err)})")
    print("  Per-class F1:")
    for pc in metrics.per_class:
        print(f"    {pc.label:<9} f1={pc.f1:.3f}  (support={pc.support})")
    print("=" * 56 + "\n")


if __name__ == "__main__":
    main()
