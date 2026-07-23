"""
v2 training-set builder — fixes the three failure modes measured in v1.

v1 diagnosis (see backend/evaluation/results/):
  1. OOD brittleness — the model over-fit KICS fixture *formatting* and calls any
     differently-styled config "compliant".
  2. Severity under-calling — misses are systematically one level down.
  3. Critical F1 = 0 — only ~30 Critical training examples.
  4. Garbled reasoning — one fixed template was parroted back degenerately.

v2 fixes (TRAIN SPLIT ONLY — eval/test are copied through untouched so the
v1-vs-v2 comparison stays honest):
  * style augmentation  — K extra copies of each example with reordered attributes,
    realistic resource names, comment/indent variation (labels unchanged)
  * Critical upweight   — Critical examples replicated ×4
  * reasoning variety   — assistant targets rendered from several phrasing templates

Usage
-----
    python -m backend.datasets.v2_builder            # data/grounded_dataset_augmented → data/grounded_dataset_v2
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from backend.datasets.grounded_builder import SYSTEM_PROMPT, _user_prompt
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]

_CRITICAL_UPWEIGHT = 4          # total copies of each Critical example (1 original + 3)
_STYLE_VARIANTS = 2             # extra style-augmented copies per train example

_RESOURCE_LABEL = re.compile(r'(resource\s+"[a-z0-9_]+"\s+")([A-Za-z0-9_-]+)(")')
_ATTR_LINE = re.compile(r"^(\s+)([a-zA-Z0-9_]+)\s*=\s*(.+)$")

_REALISTIC_NAMES = [
    "app", "web", "core", "prod_data", "main", "primary", "backend",
    "api", "internal", "shared", "platform", "svc", "ingest", "edge",
]

_COMMENTS = [
    "# managed by terraform",
    "# reviewed 2026-06",
    "# owner: platform-team",
    "# env: production",
    "",
]


# ── HCL style transforms (label-preserving) ──────────────────────────────────────

def rename_labels(hcl: str, rng: random.Random) -> str:
    """Rename resource labels to realistic names (consistent within the block)."""
    def _sub(m: re.Match) -> str:
        return f"{m.group(1)}{rng.choice(_REALISTIC_NAMES)}{m.group(3)}"
    return _RESOURCE_LABEL.sub(_sub, hcl)


def shuffle_attributes(hcl: str, rng: random.Random) -> str:
    """
    Shuffle contiguous runs of simple `key = value` lines (same indent level).
    Nested blocks, heredocs, and structure are left intact.
    """
    lines = hcl.splitlines()
    out: list[str] = []
    run: list[str] = []
    in_heredoc = False

    def flush() -> None:
        if len(run) > 1:
            rng.shuffle(run)
        out.extend(run)
        run.clear()

    for line in lines:
        if in_heredoc:
            out.append(line)
            if line.strip() in ("POLICY", "EOF", "JSON", "DATA"):
                in_heredoc = False
            continue
        if "<<" in line:  # heredoc opener — stop touching anything until it closes
            flush()
            out.append(line)
            in_heredoc = True
            continue
        if _ATTR_LINE.match(line) and "{" not in line and "}" not in line:
            run.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def vary_comments(hcl: str, rng: random.Random) -> str:
    """Occasionally add an innocuous comment line after the resource opener."""
    comment = rng.choice(_COMMENTS)
    if not comment:
        return hcl
    lines = hcl.splitlines()
    for i, line in enumerate(lines):
        if line.rstrip().endswith("{"):
            indent = " " * (len(line) - len(line.lstrip()) + 2)
            lines.insert(i + 1, f"{indent}{comment}")
            break
    return "\n".join(lines)


def style_variant(before: str, after: str, seed: int) -> tuple[str, str]:
    """One style-augmented copy of a config pair; labels/semantics unchanged."""
    rng = random.Random(seed)
    b, a = rename_labels(before, rng), rename_labels(after, random.Random(seed))  # same names both sides
    b, a = shuffle_attributes(b, rng), shuffle_attributes(a, random.Random(seed + 1))
    if rng.random() < 0.5:
        b, a = vary_comments(b, rng), vary_comments(a, random.Random(seed + 2))
    return b, a


# ── Reasoning-template variety (fixes degenerate parroting) ──────────────────────

def _introduce_reasonings(title: str, desc: str, sev: str, risk: float) -> list[str]:
    return [
        f"The change violates the policy '{title}'. {desc} Severity is {sev} with a risk score of {risk}.",
        f"This drift introduces a violation of '{title}': {desc} Assessed as {sev} (risk {risk}/10).",
        f"After the change, the resource no longer complies with '{title}'. {desc} This is a {sev}-severity issue (score {risk}).",
        f"The after state breaks '{title}'. {desc} Risk level: {sev}, {risk} out of 10.",
    ]


def _remediate_reasonings(title: str) -> list[str]:
    return [
        f"The change restores compliance with '{title}'; residual risk is minimal.",
        f"This drift is a fix: the resource now satisfies '{title}'. No security concern remains.",
        f"After the change, the resource complies with '{title}'. The drift reduces risk rather than introducing it.",
    ]


def _benign_reasonings() -> list[str]:
    return [
        "The change is cosmetic (naming/tags) and does not alter the security posture.",
        "Only identifiers or tags changed; no security-relevant attribute was modified.",
        "This drift has no security impact — the modified fields do not affect the resource's risk.",
    ]


def render_assistant(record: dict, rng: random.Random) -> str:
    sev, risk = record["severity"], float(record["risk_score"])
    title, desc = record.get("title", ""), record.get("rationale", "")
    direction = record["direction"]
    if direction == "introduce":
        reasoning = rng.choice(_introduce_reasonings(title, desc, sev, risk))
        impact = [desc or "Introduces a security/compliance violation"]
        remediation = record.get("remediation") or "Revert the attribute to its compliant value."
    elif direction == "remediate":
        reasoning = rng.choice(_remediate_reasonings(title))
        impact = ["Reduces risk; brings the resource into compliance"]
        remediation = "No action required; the drift improves the security posture."
    else:
        reasoning = rng.choice(_benign_reasonings())
        impact = ["No security impact"]
        remediation = "No action required."
    return json.dumps({
        "severity": sev,
        "risk_score": round(risk, 1),
        "reasoning": reasoning,
        "impact": impact,
        "remediation_summary": remediation,
        "policy_id": record.get("policy_uid", ""),
        "cwe": str(record.get("cwe", "")),
        "confidence": 0.9,
    }, ensure_ascii=False)


# ── Chat rendering ────────────────────────────────────────────────────────────────

def chat_record(record: dict, before: str, after: str, rng: random.Random) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(record["resource_type"], before, after)},
            {"role": "assistant", "content": render_assistant(record, rng)},
        ]
    }


# ── Build ─────────────────────────────────────────────────────────────────────────

def build_v2(base_dir: Path, out_dir: Path, seed: int = 42) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats: dict = {}

    # eval/test: copy through UNTOUCHED (canonical + chat) for an honest comparison
    for split in ("eval", "test"):
        for suffix in (".jsonl", ".chat.jsonl"):
            src = base_dir / f"{split}{suffix}"
            (out_dir / f"{split}{suffix}").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    # train: re-render with reasoning variety + style augmentation + Critical upweight
    train = [json.loads(l) for l in (base_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out_canonical: list[dict] = []
    out_chat: list[dict] = []

    for rec in train:
        copies = _CRITICAL_UPWEIGHT if rec["severity"] == "Critical" else 1
        for c in range(copies):
            # original formatting (fresh reasoning template each copy)
            out_canonical.append(rec)
            out_chat.append(chat_record(rec, rec["before_config"], rec["after_config"], rng))
            # style-augmented variants
            for v in range(_STYLE_VARIANTS):
                seed_v = hash((rec["id"], c, v)) & 0xFFFFFF
                b, a = style_variant(rec["before_config"], rec["after_config"], seed_v)
                aug = {**rec, "id": f"{rec['id']}_s{c}{v}", "origin": rec.get("origin", "") + "+style"}
                out_canonical.append(aug)
                out_chat.append(chat_record(aug, b, a, rng))

    order = list(range(len(out_chat)))
    rng.shuffle(order)
    with (out_dir / "train.jsonl").open("w", encoding="utf-8") as fc, \
         (out_dir / "train.chat.jsonl").open("w", encoding="utf-8") as fh:
        for i in order:
            fc.write(json.dumps(out_canonical[i], ensure_ascii=False) + "\n")
            fh.write(json.dumps(out_chat[i], ensure_ascii=False) + "\n")

    # leakage guard: no augmented train user-message may equal an eval/test user-message
    held = set()
    for split in ("eval", "test"):
        for l in (out_dir / f"{split}.chat.jsonl").read_text(encoding="utf-8").splitlines():
            held.add(json.loads(l)["messages"][1]["content"])
    leaks = sum(1 for r in out_chat if r["messages"][1]["content"] in held)

    from collections import Counter
    sev = Counter(r["severity"] for r in out_canonical)
    stats = {
        "train_v1": len(train),
        "train_v2": len(out_chat),
        "critical_upweight": _CRITICAL_UPWEIGHT,
        "style_variants_per_example": _STYLE_VARIANTS,
        "train_severity": dict(sev),
        "leak_train_vs_evaltest_prompts": leaks,
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("v2_built", **stats)
    return stats


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the v2 (style-diverse, Critical-upweighted) training set")
    parser.add_argument("--base", default=str(_REPO_ROOT / "semantic-drift-detection/data/grounded_dataset_augmented"))
    parser.add_argument("--out", default=str(_REPO_ROOT / "semantic-drift-detection/data/grounded_dataset_v2"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    stats = build_v2(Path(args.base), Path(args.out), seed=args.seed)
    print("\n" + "=" * 60)
    print("  V2 TRAINING SET BUILT")
    print("=" * 60)
    print(f"  Train v1 → v2      : {stats['train_v1']} → {stats['train_v2']}")
    print(f"  Critical upweight  : ×{stats['critical_upweight']}")
    print(f"  Style variants     : +{stats['style_variants_per_example']} per example")
    print(f"  Train severities   : {stats['train_severity']}")
    print(f"  Prompt leakage     : {stats['leak_train_vs_evaltest_prompts']} (must be 0)")
    print(f"  eval/test          : copied through UNTOUCHED (honest v1-vs-v2 comparison)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
