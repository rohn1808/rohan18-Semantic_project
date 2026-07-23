"""
Qualitative evaluation — curated worked examples for the dissertation report.

Selects a diverse, severity-balanced set of *unseen-policy* test cases, runs the
fine-tuned model (via Ollama) on each, and renders publication-ready artefacts:

  examples.md    — worked examples (before/after HCL, gold vs prediction, reasoning)
  examples.tex   — LaTeX summary table for direct inclusion in the dissertation
  examples.json  — raw predictions for reproducibility

The model is queried with the EXACT prompt used in training/inference (imported
from the dataset builder), so what the report shows is what the system does.

Usage
-----
    ollama create semantic-drift -f deploy/ollama/Modelfile
    python -m backend.evaluation.report_examples --model semantic-drift \
        --dataset data/grounded_dataset_augmented/test.jsonl --n 10 --out backend/evaluation/results/report_examples
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import time
from pathlib import Path
from typing import Any, Callable

from backend.datasets.grounded_builder import SYSTEM_PROMPT, _user_prompt
from backend.evaluation.ollama_eval import ollama_chat
from backend.llm.reasoning_engine import _extract_json
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_SEV_ORDER = ["Critical", "High", "Medium", "Low"]
_MAX_CFG_DISPLAY = 1400


# ── Selection ────────────────────────────────────────────────────────────────────

def load_examples(dataset_path: str | Path) -> list[dict[str, Any]]:
    """Load canonical GroundedDriftExample records (test.jsonl, not the .chat variant)."""
    rows = [
        json.loads(line)
        for line in Path(dataset_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if rows and "messages" in rows[0]:
        raise ValueError(
            "Pass the canonical test.jsonl (rich fields), not test.chat.jsonl. "
            "The chat file lacks resource_type/title/direction needed for the report."
        )
    return rows


def select_examples(records: list[dict], n: int = 10, seed: int = 42) -> list[dict]:
    """Severity-balanced, resource-diverse curated subset (deterministic)."""
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {s: [] for s in _SEV_ORDER}
    for r in records:
        pools.setdefault(r.get("severity", "Low"), []).append(r)
    for s in pools:
        rng.shuffle(pools[s])

    picked: list[dict] = []
    seen_rt: set[str] = set()
    seen_dir: collections.Counter = collections.Counter()
    # round-robin across severities, preferring unseen resource_type then rarer direction
    while len(picked) < n and any(pools[s] for s in _SEV_ORDER):
        for s in _SEV_ORDER:
            if len(picked) >= n or not pools[s]:
                continue
            pool = pools[s]
            idx = next(
                (i for i, r in enumerate(pool) if r["resource_type"] not in seen_rt),
                min(range(len(pool)), key=lambda i: seen_dir[pool[i]["direction"]]),
            )
            r = pool.pop(idx)
            picked.append(r)
            seen_rt.add(r["resource_type"])
            seen_dir[r["direction"]] += 1
    return picked[:n]


# ── Model query ──────────────────────────────────────────────────────────────────

def run_example(
    model: str,
    record: dict,
    host: str,
    chat_fn: Callable[[str, list[dict], str], str],
) -> dict[str, Any]:
    """Query the model on one example; return gold + prediction + match info."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _user_prompt(
            record["resource_type"], record["before_config"], record["after_config"])},
    ]
    t0 = time.monotonic()
    try:
        raw = chat_fn(model, messages, host)
    except Exception as exc:  # noqa: BLE001 — one failure must not abort the report
        logger.warning("model_call_failed", id=record.get("id"), error=str(exc))
        raw = ""
    latency_ms = (time.monotonic() - t0) * 1000

    try:
        pred = _extract_json(raw)
    except ValueError:
        pred = {}

    pred_sev = pred.get("severity") if pred.get("severity") in _SEV_ORDER else None
    true_risk = float(record["risk_score"])
    try:
        pred_risk = float(pred["risk_score"])
        risk_err = abs(pred_risk - true_risk)
    except (KeyError, TypeError, ValueError):
        pred_risk, risk_err = None, None

    return {
        "id": record.get("id"),
        "resource_type": record["resource_type"],
        "direction": record["direction"],
        "title": record.get("title", ""),
        "cwe": record.get("cwe", ""),
        "source_id": record.get("source_id", ""),
        "before_config": record["before_config"],
        "after_config": record["after_config"],
        "true_severity": record["severity"],
        "true_risk": true_risk,
        "pred_severity": pred_sev,
        "pred_risk": pred_risk,
        "reasoning": pred.get("reasoning", ""),
        "remediation": pred.get("remediation_summary", ""),
        "confidence": pred.get("confidence"),
        "severity_match": pred_sev == record["severity"],
        "risk_abs_err": risk_err,
        "latency_ms": round(latency_ms, 1),
        "raw": raw,
    }


# ── Rendering ────────────────────────────────────────────────────────────────────

def _fmt_risk(v) -> str:
    return f"{v:.1f}" if isinstance(v, (int, float)) else "—"


def _clip(cfg: str) -> str:
    cfg = cfg.strip()
    return cfg if len(cfg) <= _MAX_CFG_DISPLAY else cfg[:_MAX_CFG_DISPLAY] + "\n# … (truncated)"


def _summary_stats(results: list[dict]) -> dict:
    n = len(results)
    sev_ok = sum(1 for r in results if r["severity_match"])
    errs = [r["risk_abs_err"] for r in results if r["risk_abs_err"] is not None]
    return {
        "n": n,
        "severity_correct": sev_ok,
        "severity_acc": sev_ok / n if n else 0.0,
        "risk_mae": sum(errs) / len(errs) if errs else None,
    }


def render_markdown(results: list[dict], model: str, dataset: str) -> str:
    st = _summary_stats(results)
    out: list[str] = []
    out.append("# Qualitative Evaluation — Fine-tuned Qwen2.5-Coder-3B (Approach C)\n")
    out.append(
        f"**Model:** `{model}`  ·  **Test set:** `{dataset}` (policy-disjoint — the governing "
        f"policies were never seen in training)  ·  **Examples shown:** {st['n']}\n"
    )
    acc = f"{st['severity_correct']}/{st['n']} ({st['severity_acc']*100:.0f}%)"
    mae = f"{st['risk_mae']:.2f}" if st["risk_mae"] is not None else "—"
    out.append(f"**Severity accuracy (these examples):** {acc}  ·  **Risk-score MAE:** {mae} (0–10 scale)\n")

    # summary table
    out.append("## Summary\n")
    out.append("| # | Resource | Drift | Governing policy (CWE) | True | Predicted | ✓ |")
    out.append("|---|----------|-------|------------------------|------|-----------|:-:|")
    for i, r in enumerate(results, 1):
        pol = r["title"] + (f" (CWE-{r['cwe']})" if r["cwe"] else "")
        true = f"{r['true_severity']} ({_fmt_risk(r['true_risk'])})"
        pred = f"{r['pred_severity'] or '?'} ({_fmt_risk(r['pred_risk'])})"
        tick = "✓" if r["severity_match"] else "✗"
        out.append(f"| {i} | `{r['resource_type']}` | {r['direction']} | {pol} | {true} | {pred} | {tick} |")
    out.append("")

    # worked examples
    out.append("## Worked examples\n")
    for i, r in enumerate(results, 1):
        out.append(f"### Example {i} — `{r['resource_type']}` · {r['direction']} drift\n")
        pol = r["title"] or r["source_id"]
        out.append(f"**Governing policy:** {pol}"
                   + (f" · CWE-{r['cwe']}" if r["cwe"] else "")
                   + (f" · KICS `{r['source_id']}`" if r["source_id"] else "") + "\n")
        out.append("**Before (declared / compliant):**\n")
        out.append("```hcl\n" + _clip(r["before_config"]) + "\n```\n")
        out.append("**After (live / current state):**\n")
        out.append("```hcl\n" + _clip(r["after_config"]) + "\n```\n")
        out.append(f"**Ground truth:** severity **{r['true_severity']}**, risk **{_fmt_risk(r['true_risk'])}**/10\n")
        conf = f", confidence {r['confidence']}" if r["confidence"] is not None else ""
        out.append(f"**Model prediction:** severity **{r['pred_severity'] or '(unparsed)'}**, "
                   f"risk **{_fmt_risk(r['pred_risk'])}**/10{conf}\n")
        if r["reasoning"]:
            out.append(f"> {r['reasoning']}\n")
        if r["remediation"]:
            out.append(f"**Remediation:** {r['remediation']}\n")
        verdict = "✓ severity correct" if r["severity_match"] else "✗ severity mismatch"
        rerr = f" · risk error {r['risk_abs_err']:.1f}" if r["risk_abs_err"] is not None else ""
        out.append(f"**Result:** {verdict}{rerr}\n")
        out.append("---\n")
    return "\n".join(out)


def render_latex(results: list[dict], model: str) -> str:
    def esc(s: str) -> str:
        return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%").replace("#", r"\#")

    lines = [
        "% Qualitative evaluation summary — auto-generated by report_examples.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Worked examples: fine-tuned Qwen2.5-Coder-3B on unseen-policy drift cases. "
        "Severity is categorical; risk is on a 0--10 scale.}",
        "\\label{tab:qualitative-examples}",
        "\\small",
        "\\begin{tabular}{clllll c}",
        "\\toprule",
        "\\# & Resource & Drift & True (risk) & Pred.\\ (risk) & CWE & OK \\\\",
        "\\midrule",
    ]
    for i, r in enumerate(results, 1):
        lines.append(
            f"{i} & \\texttt{{{esc(r['resource_type'])}}} & {esc(r['direction'])} & "
            f"{r['true_severity']} ({_fmt_risk(r['true_risk'])}) & "
            f"{r['pred_severity'] or '?'} ({_fmt_risk(r['pred_risk'])}) & "
            f"{esc(r['cwe']) or '--'} & {'$\\checkmark$' if r['severity_match'] else '$\\times$'} \\\\"
        )
    st = _summary_stats(results)
    mae = f"{st['risk_mae']:.2f}" if st["risk_mae"] is not None else "--"
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        f"\\\\[2pt]\\footnotesize Severity accuracy {st['severity_correct']}/{st['n']} "
        f"({st['severity_acc']*100:.0f}\\%), risk MAE {mae}. Model: \\texttt{{{esc(model)}}}.",
        "\\end{table}",
    ]
    return "\n".join(lines)


# ── Orchestration ────────────────────────────────────────────────────────────────

def build_report(
    model: str,
    dataset_path: str | Path,
    out_dir: str | Path,
    n: int = 10,
    host: str = "http://localhost:11434",
    seed: int = 42,
    chat_fn: Callable[[str, list[dict], str], str] | None = None,
) -> dict[str, Path]:
    chat_fn = chat_fn or ollama_chat
    records = load_examples(dataset_path)
    chosen = select_examples(records, n=n, seed=seed)
    logger.info("report_examples_selected", n=len(chosen))

    results = [run_example(model, r, host, chat_fn) for r in chosen]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "markdown": out_dir / "examples.md",
        "latex": out_dir / "examples.tex",
        "json": out_dir / "examples.json",
    }
    paths["markdown"].write_text(render_markdown(results, model, str(dataset_path)), encoding="utf-8")
    paths["latex"].write_text(render_latex(results, model), encoding="utf-8")
    paths["json"].write_text(json.dumps(results, indent=2), encoding="utf-8")
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate report-ready worked examples from the fine-tuned model")
    parser.add_argument("--model", default="semantic-drift", help="Ollama model name")
    parser.add_argument("--dataset", default="data/grounded_dataset_augmented/test.jsonl",
                        help="Canonical test.jsonl (NOT the .chat.jsonl variant)")
    parser.add_argument("--n", type=int, default=10, help="Number of curated examples")
    parser.add_argument("--host", default="http://localhost:11434")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="backend/evaluation/results/report_examples")
    args = parser.parse_args(argv)

    paths = build_report(args.model, args.dataset, args.out, n=args.n, host=args.host, seed=args.seed)
    data = json.loads(paths["json"].read_text())
    st = _summary_stats(data)
    print("\n" + "=" * 56)
    print(f"  Report examples — model: {args.model}")
    print("=" * 56)
    print(f"  Examples      : {st['n']}")
    print(f"  Severity acc  : {st['severity_correct']}/{st['n']} ({st['severity_acc']*100:.0f}%)")
    print(f"  Risk MAE      : {st['risk_mae']:.2f}" if st["risk_mae"] is not None else "  Risk MAE      : —")
    for k, v in paths.items():
        print(f"  {k:<9} -> {v}")
    print("=" * 56 + "\n")


if __name__ == "__main__":
    main()
