"""
Grounded dataset builder — turns the KICS policy pairs (from the grounding KB)
into a policy-anchored, leakage-free, 0–10-scored instruction dataset.

Fixes the three flaws of the old synthetic generator:
  * labels come from an external authority (KICS severity + risk score), not the author
  * split is BY POLICY → no scenario (or config text) leaks across train/test
  * both drift directions are taught (introduce = severe, remediate/benign = safe)

Outputs (to data/grounded_dataset/):
  {train,eval,test}.jsonl        — canonical GroundedDriftExample records
  {train,eval,test}.chat.jsonl   — chat/messages format for MLX / Unsloth fine-tuning
  dataset_stats.json             — distributions + leakage check

Usage
-----
    python -m backend.datasets.grounded_builder
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from backend.datasets.grounded_models import DriftDirection, GroundedDriftExample
from backend.drift_detection.models import Provider, Severity
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_MAX_CFG_CHARS = 3500
_RESOURCE_RE = re.compile(r'resource\s+"([a-z0-9_]+)"', re.IGNORECASE)
_PROVIDER_MAP = {"aws": Provider.AWS, "azure": Provider.AZURE, "gcp": Provider.GCP}

SYSTEM_PROMPT = (
    "You are a senior Infrastructure-as-Code security analyst. You are given a Terraform "
    "configuration change as a before/after pair. Assess the CURRENT (after) state for "
    "security and compliance drift. Respond ONLY with a JSON object with keys: "
    "severity (one of Critical, High, Medium, Low), risk_score (float 0-10), reasoning, "
    "impact (list of strings), remediation_summary, policy_id, cwe, confidence (float 0-1)."
)


# ── Helpers ──────────────────────────────────────────────────────────────────────

def _read_cfg(rel_path: str, repo_root: Path) -> str | None:
    p = repo_root / rel_path
    try:
        txt = p.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None
    return txt[:_MAX_CFG_CHARS] if txt else None


def _primary_resource_type(policy: dict, after_cfg: str) -> str:
    rts = policy.get("resource_types") or []
    if rts:
        return rts[0]
    m = _RESOURCE_RE.search(after_cfg)
    return m.group(1) if m else "unknown"


def _cosmetic_mutate(hcl: str) -> str:
    """Apply a security-neutral change (resource name + a tag/name value)."""
    out = re.sub(r'(resource\s+"[a-z0-9_]+"\s+")([a-zA-Z0-9_-]+)(")', r"\1\2_renamed\3", hcl, count=1)
    if out == hcl:  # nothing renamed → tweak a Name tag if present, else append a tag
        out = re.sub(r'(Name\s*=\s*")([^"]*)(")', r"\1\2-v2\3", hcl, count=1)
    return out


def _output_json(direction: DriftDirection, severity: Severity, risk: float, policy: dict) -> str:
    title = policy.get("title", "")
    cwe = str(policy.get("cwe", ""))
    if direction == DriftDirection.INTRODUCE:
        reasoning = (
            f"The after state violates the policy '{title}': {policy.get('description','')} "
            f"This raises the resource's risk to {severity.value} (score {risk})."
        )
        impact = [policy.get("description", "Introduces a security/compliance violation")]
        remediation = policy.get("remediation") or "Revert the attribute to its compliant value."
    elif direction == DriftDirection.REMEDIATE:
        reasoning = (
            f"The after state is compliant with '{title}'. The change removes a previously "
            "violating configuration, so residual risk is minimal."
        )
        impact = ["Reduces risk; brings the resource into compliance"]
        remediation = "No action required; the drift improves the security posture."
    else:  # BENIGN
        reasoning = (
            "The change is cosmetic (naming/tags) and does not affect the security or "
            "compliance posture of the resource."
        )
        impact = ["No security impact"]
        remediation = "No action required."

    payload = {
        "severity": severity.value,
        "risk_score": round(risk, 1),
        "reasoning": reasoning,
        "impact": impact,
        "remediation_summary": remediation,
        "policy_id": policy.get("policy_uid", ""),
        "cwe": cwe,
        "confidence": 0.9,
    }
    return json.dumps(payload, ensure_ascii=False)


def _user_prompt(resource_type: str, before: str, after: str) -> str:
    return (
        f"Resource type: {resource_type}\nProvider: aws\n\n"
        f"--- BEFORE ---\n{before}\n\n--- AFTER (current state) ---\n{after}\n\n"
        "Analyse the after state for security/compliance drift."
    )


# ── Example construction ─────────────────────────────────────────────────────────

def build_examples(
    kb_path: Path,
    repo_root: Path,
    n_introduce: int = 3,
    n_remediate: int = 1,
    n_benign: int = 1,
) -> list[GroundedDriftExample]:
    records = json.loads(kb_path.read_text(encoding="utf-8"))["records"]
    kics = [r for r in records if r["source"] == "kics" and r["risk_score"] is not None]
    logger.info("kics_policies_loaded", count=len(kics))

    examples: list[GroundedDriftExample] = []
    counter = 0

    for policy in kics:
        sev = policy.get("severity")
        if not sev:
            continue
        severity = Severity(sev)
        risk = float(policy["risk_score"])
        provider = _PROVIDER_MAP.get(policy.get("provider", "aws"), Provider.AWS)

        pos = [c for c in (_read_cfg(p, repo_root) for p in policy["example_violating"]) if c]
        neg = [c for c in (_read_cfg(p, repo_root) for p in policy["example_compliant"]) if c]
        if not pos or not neg:
            continue
        rt = _primary_resource_type(policy, pos[0])

        def add(direction: DriftDirection, before: str, after: str, sv: Severity, rk: float):
            nonlocal counter
            counter += 1
            examples.append(
                GroundedDriftExample(
                    id=f"gd_{counter:05d}",
                    policy_uid=policy["policy_uid"],
                    source_id=policy["source_id"],
                    provider=provider,
                    resource_type=rt,
                    direction=direction,
                    before_config=before,
                    after_config=after,
                    severity=sv,
                    risk_score=rk,
                    cwe=str(policy.get("cwe", "")),
                    category=policy.get("category", ""),
                    title=policy.get("title", ""),
                    rationale=policy.get("description", ""),
                    remediation=policy.get("remediation", ""),
                    reference_url=policy.get("reference_url", ""),
                )
            )

        # introduce: compliant → violating  (risk = policy risk)
        for i in range(min(n_introduce, len(pos), len(neg))):
            add(DriftDirection.INTRODUCE, neg[i % len(neg)], pos[i], severity, risk)
        # remediate: violating → compliant  (safe)
        for i in range(min(n_remediate, len(pos), len(neg))):
            add(DriftDirection.REMEDIATE, pos[i], neg[i % len(neg)], Severity.LOW, 0.0)
        # benign: cosmetic change on a compliant config
        for i in range(min(n_benign, len(neg))):
            add(DriftDirection.BENIGN, neg[i], _cosmetic_mutate(neg[i]), Severity.LOW, 0.5)

    logger.info("examples_built", total=len(examples))
    return examples


# ── Leakage-free stratified split (by policy) ────────────────────────────────────

def split_by_policy(
    examples: list[GroundedDriftExample],
    train_ratio: float = 0.8,
    eval_ratio: float = 0.1,
    seed: int = 42,
) -> list[GroundedDriftExample]:
    rng = random.Random(seed)
    # map policy → its severity (use the introduce severity = policy severity)
    pol_sev: dict[str, str] = {}
    pol_examples: dict[str, list[GroundedDriftExample]] = {}
    for ex in examples:
        pol_examples.setdefault(ex.policy_uid, []).append(ex)
        if ex.direction == DriftDirection.INTRODUCE:
            pol_sev[ex.policy_uid] = ex.severity.value
    # stratify policies by their (introduce) severity
    by_sev: dict[str, list[str]] = {}
    for pol in pol_examples:
        by_sev.setdefault(pol_sev.get(pol, "Low"), []).append(pol)

    assignment: dict[str, str] = {}
    for sev, pols in by_sev.items():
        rng.shuffle(pols)
        n = len(pols)
        n_train = int(n * train_ratio)
        n_eval = int(n * eval_ratio)
        for p in pols[:n_train]:
            assignment[p] = "train"
        for p in pols[n_train:n_train + n_eval]:
            assignment[p] = "eval"
        for p in pols[n_train + n_eval:]:
            assignment[p] = "test"

    for ex in examples:
        ex.split = assignment.get(ex.policy_uid, "train")
    return examples


def scrub_leakage(examples: list[GroundedDriftExample]) -> tuple[list[GroundedDriftExample], int]:
    """Drop eval/test examples whose before/after config text also appears in train.

    Split is already by policy, but a few generic .tf fixtures are reused across
    different KICS policies; this guarantees zero config overlap train↔{eval,test}.
    """
    train_cfgs: set[str] = set()
    for e in examples:
        if e.split == "train":
            train_cfgs.add(e.before_config)
            train_cfgs.add(e.after_config)
    kept, dropped = [], 0
    for e in examples:
        if e.split in ("eval", "test") and (e.before_config in train_cfgs or e.after_config in train_cfgs):
            dropped += 1
            continue
        kept.append(e)
    logger.info("leakage_scrubbed", dropped=dropped)
    return kept, dropped


def cap_low(
    examples: list[GroundedDriftExample], max_low_fraction: float = 0.55, seed: int = 42
) -> list[GroundedDriftExample]:
    """Down-sample the (safe) Low class per split so it doesn't dominate."""
    rng = random.Random(seed)
    kept: list[GroundedDriftExample] = []
    for split in ("train", "eval", "test"):
        rows = [e for e in examples if e.split == split]
        low = [e for e in rows if e.severity == Severity.LOW]
        non = [e for e in rows if e.severity != Severity.LOW]
        if non and max_low_fraction < 1.0:
            max_low = int(len(non) * max_low_fraction / (1 - max_low_fraction))
            if len(low) > max_low:
                rng.shuffle(low)
                low = low[:max_low]
        kept.extend(non + low)
    return kept


# ── Writers ──────────────────────────────────────────────────────────────────────

def _chat_record(ex: GroundedDriftExample) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_prompt(ex.resource_type, ex.before_config, ex.after_config)},
            {"role": "assistant", "content": _output_json(
                ex.direction, ex.severity, ex.risk_score,
                {"title": ex.title, "description": ex.rationale, "remediation": ex.remediation,
                 "policy_uid": ex.policy_uid, "cwe": ex.cwe},
            )},
        ]
    }


def write_splits(examples: list[GroundedDriftExample], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "eval": 0, "test": 0}
    for split in ("train", "eval", "test"):
        rows = [e for e in examples if e.split == split]
        counts[split] = len(rows)
        with (out_dir / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for e in rows:
                fh.write(e.model_dump_json() + "\n")
        with (out_dir / f"{split}.chat.jsonl").open("w", encoding="utf-8") as fh:
            for e in rows:
                fh.write(json.dumps(_chat_record(e), ensure_ascii=False) + "\n")
    return counts


def compute_stats(examples: list[GroundedDriftExample]) -> dict:
    from collections import Counter

    def dist(pred):
        return dict(Counter(pred(e) for e in examples))

    # leakage check: no config text shared across splits
    split_cfgs: dict[str, set[str]] = {"train": set(), "eval": set(), "test": set()}
    for e in examples:
        split_cfgs[e.split].add(e.after_config)
        split_cfgs[e.split].add(e.before_config)
    tr, te = split_cfgs["train"], split_cfgs["test"]
    leak = len(tr & te)

    return {
        "total": len(examples),
        "by_split": dist(lambda e: e.split),
        "by_severity": dist(lambda e: e.severity.value),
        "by_direction": dist(lambda e: e.direction.value),
        "distinct_policies": len({e.policy_uid for e in examples}),
        "risk_score_buckets": dict(sorted(Counter(int(e.risk_score) for e in examples).items())),
        "leakage_train_test_shared_configs": leak,
    }


# ── CLI ──────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the grounded, leakage-free drift dataset")
    parser.add_argument("--kb", default=str(_REPO_ROOT / "semantic-drift-detection/backend/grounding/kb/grounding_kb.json"))
    parser.add_argument("--repo-root", default=str(_REPO_ROOT))
    parser.add_argument("--out", default=str(_REPO_ROOT / "semantic-drift-detection/data/grounded_dataset"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-low-fraction", type=float, default=0.55)
    args = parser.parse_args(argv)

    examples = build_examples(Path(args.kb), Path(args.repo_root))
    examples = split_by_policy(examples, seed=args.seed)
    examples, dropped = scrub_leakage(examples)
    examples = cap_low(examples, max_low_fraction=args.max_low_fraction, seed=args.seed)
    counts = write_splits(examples, Path(args.out))
    stats = compute_stats(examples)
    (Path(args.out) / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("\n" + "=" * 60)
    print("  GROUNDED DATASET BUILT")
    print("=" * 60)
    print(f"  Total examples     : {stats['total']}")
    print(f"  Distinct policies  : {stats['distinct_policies']}")
    print(f"  By split           : {counts}")
    print(f"  By severity        : {stats['by_severity']}")
    print(f"  By direction       : {stats['by_direction']}")
    print(f"  Risk 0-10 buckets  : {stats['risk_score_buckets']}")
    print(f"  Train/Test leakage : {stats['leakage_train_test_shared_configs']} shared configs")
    print(f"  Output dir         : {args.out}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
