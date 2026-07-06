"""
Dissertation figures — renders the A/B/C results into publication-ready charts.

Reads the merged comparison JSON (backend/evaluation/results/local_bc_compare.json)
and writes PNGs to backend/evaluation/results/figures/:

  fig1_approach_comparison.png  — macro-F1 + accuracy for A / B / C
  fig2_per_class_f1.png         — per-severity F1 for A / B / C
  fig3_risk_mae.png             — 0–10 risk-score error, B vs C

Usage
-----
    python -m backend.evaluation.plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[3]

# Colour-blind-safe palette: A grey, B blue, C green
_COLORS = {"A": "#8C8C8C", "B": "#3B7DD8", "C": "#2CA02C"}
_LABELS = {
    "A_rule_based": ("A · Rule-based", "A"),
    "B_zeroshot_base": ("B · Zero-shot LLM", "B"),
    "C_finetuned": ("C · Fine-tuned LLM", "C"),
}
_CLASSES = ["Critical", "High", "Medium", "Low"]


def _annotate(ax, bars, fmt="{:.3f}"):
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")


def fig_approach_comparison(data: dict, out: Path) -> Path:
    keys = [k for k in _LABELS if k in data]
    metrics = [("macro_f1", "Macro-F1"), ("accuracy", "Accuracy")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (m, title) in zip(axes, metrics):
        vals = [data[k][m] for k in keys]
        colors = [_COLORS[_LABELS[k][1]] for k in keys]
        bars = ax.bar([_LABELS[k][0] for k in keys], vals, color=colors, width=0.6)
        _annotate(ax, bars)
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, max(vals) * 1.25)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", labelrotation=12)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Drift-severity classification — Approach comparison (unseen-policy test, n=156)",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_per_class(data: dict, out: Path) -> Path:
    keys = [k for k in _LABELS if k in data]
    x = range(len(_CLASSES))
    width = 0.25
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, k in enumerate(keys):
        pc = data[k].get("per_class_f1", {})
        vals = [pc.get(c, 0.0) for c in _CLASSES]
        offset = (i - (len(keys) - 1) / 2) * width
        bars = ax.bar([xi + offset for xi in x], vals, width,
                      label=_LABELS[k][0], color=_COLORS[_LABELS[k][1]])
        _annotate(ax, bars, fmt="{:.2f}")
    ax.set_xticks(list(x))
    ax.set_xticklabels(_CLASSES)
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 0.8)
    ax.set_title("Per-severity F1 — where each approach wins and loses", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.5, -0.16, "Critical n=2 in test → not learnable; rules score 0 on Critical & Medium (7.1% coverage)",
            transform=ax.transAxes, ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def fig_risk_mae(data: dict, out: Path) -> Path | None:
    pairs = [(k, data[k]["risk_mae"]) for k in ("B_zeroshot_base", "C_finetuned")
             if k in data and data[k].get("risk_mae") is not None]
    if not pairs:
        return None
    fig, ax = plt.subplots(figsize=(5, 4.2))
    labels = [_LABELS[k][0] for k, _ in pairs]
    vals = [v for _, v in pairs]
    colors = [_COLORS[_LABELS[k][1]] for k, _ in pairs]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    _annotate(ax, bars, fmt="{:.2f}")
    ax.set_ylabel("Mean absolute error (0–10 scale)")
    ax.set_title("Risk-score error — lower is better", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render A/B/C dissertation figures")
    parser.add_argument("--results", default=str(_REPO_ROOT / "semantic-drift-detection/backend/evaluation/results/local_bc_compare.json"))
    parser.add_argument("--out", default=str(_REPO_ROOT / "semantic-drift-detection/backend/evaluation/results/figures"))
    args = parser.parse_args(argv)

    data = json.loads(Path(args.results).read_text(encoding="utf-8"))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = [
        fig_approach_comparison(data, out_dir / "fig1_approach_comparison.png"),
        fig_per_class(data, out_dir / "fig2_per_class_f1.png"),
        fig_risk_mae(data, out_dir / "fig3_risk_mae.png"),
    ]
    print("Figures written:")
    for p in saved:
        if p:
            print(f"  {p}")


if __name__ == "__main__":
    main()
