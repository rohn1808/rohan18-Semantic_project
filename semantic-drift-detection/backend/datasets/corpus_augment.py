"""
Corpus-scan augmentation — turns real KICS findings on the datasource repos into
policy-anchored labeled examples, and merges them with the fixture-based dataset.

Each KICS finding gives a REAL violating config from a real repo; its `query_id`
maps to the grounding KB → severity + 0–10 risk + rationale. We pair that real
violating block (after) with the policy's compliant fixture (before), label it
from the policy, and tag origin="corpus_scan".

Merge respects the existing leakage-free split: augmented examples for a policy
land in the SAME split that policy already has (new policies are stratified in).

Outputs `data/grounded_dataset_augmented/` (base + real-world) so you can ablate
fixtures-only vs fixtures+real-world.

Usage
-----
    python -m backend.datasets.corpus_augment --scan <kics_findings.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from backend.datasets.grounded_builder import (
    _MAX_CFG_CHARS,
    _read_cfg,
    compute_stats,
    write_splits,
)
from backend.datasets.grounded_models import DriftDirection, GroundedDriftExample
from backend.drift_detection.models import Provider, Severity
from backend.utils.logger import get_logger

logger = get_logger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BLOCK_START = re.compile(r'^\s*(resource|module|data)\s+"')
_SEV_MAP = {"CRITICAL": Severity.CRITICAL, "HIGH": Severity.HIGH,
            "MEDIUM": Severity.MEDIUM, "LOW": Severity.LOW, "INFO": Severity.LOW, "TRACE": Severity.LOW}
_MAX_PER_POLICY = 25


# ── Real-config block extraction ─────────────────────────────────────────────────

def extract_block(repo_root: Path, file_name: str, line: int, window: int = 14) -> str | None:
    """Extract the enclosing resource/module block around a flagged line."""
    p = repo_root / file_name
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    if not lines:
        return None
    idx = min(max(line - 1, 0), len(lines) - 1)

    start = next((i for i in range(idx, -1, -1) if _BLOCK_START.match(lines[i])), None)
    if start is None:
        lo, hi = max(0, idx - window), min(len(lines), idx + window)
        block = "\n".join(lines[lo:hi])
        return block[:_MAX_CFG_CHARS] if len(block.strip()) >= 20 else None

    depth, end, seen = 0, None, False
    for j in range(start, len(lines)):
        depth += lines[j].count("{") - lines[j].count("}")
        seen = seen or "{" in lines[j]
        if seen and depth <= 0:
            end = j
            break
    if end is None:
        end = min(len(lines) - 1, start + window * 2)
    block = "\n".join(lines[start:end + 1])
    return block[:_MAX_CFG_CHARS] if len(block.strip()) >= 20 else None


# ── KB + base-split loading ──────────────────────────────────────────────────────

def load_kb_by_source_id(kb_path: Path) -> dict[str, dict]:
    records = json.loads(kb_path.read_text(encoding="utf-8"))["records"]
    return {r["source_id"]: r for r in records if r["source"] == "kics"}


def load_base_split(base_dir: Path) -> tuple[list[GroundedDriftExample], dict[str, str]]:
    examples: list[GroundedDriftExample] = []
    for split in ("train", "eval", "test"):
        f = base_dir / f"{split}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ex = GroundedDriftExample.model_validate_json(line)
                ex.split = split
                examples.append(ex)
    pol_split = {e.policy_uid: e.split for e in examples}
    return examples, pol_split


def _split_for_new_policy(policy_uid: str) -> str:
    """Deterministic 80/10/10 split for policies not present in the base dataset."""
    h = int(hashlib.md5(policy_uid.encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else ("eval" if h == 8 else "test")


# ── Build augmented examples from a KICS scan ────────────────────────────────────

def build_augmented(
    scan_path: Path, kb_path: Path, repo_root: Path, pol_split: dict[str, str]
) -> list[GroundedDriftExample]:
    scan = json.loads(scan_path.read_text(encoding="utf-8"))
    kb = load_kb_by_source_id(kb_path)

    out: list[GroundedDriftExample] = []
    seen_after: set[str] = set()
    per_policy: dict[str, int] = {}
    counter = 0

    for query in scan.get("queries", []):
        qid = query.get("query_id", "")
        rec = kb.get(qid)
        if not rec or not rec.get("severity"):
            continue
        policy_uid = rec["policy_uid"]
        severity = _SEV_MAP.get(str(query.get("severity", "")).upper()) or Severity(rec["severity"])
        risk = float(query.get("risk_score") or rec.get("risk_score") or 0.0)

        # compliant reference (before) = policy's negative fixture
        before = next((c for c in (_read_cfg(p, repo_root) for p in rec.get("example_compliant", [])) if c), None)
        if not before:
            continue
        split = pol_split.get(policy_uid) or _split_for_new_policy(policy_uid)

        for f in query.get("files", []):
            if per_policy.get(policy_uid, 0) >= _MAX_PER_POLICY:
                break
            after = extract_block(repo_root, f.get("file_name", ""), int(f.get("line", 1) or 1))
            if not after:
                continue
            key = f"{policy_uid}|{after}"
            if after == before or key in seen_after:
                continue
            seen_after.add(key)
            per_policy[policy_uid] = per_policy.get(policy_uid, 0) + 1
            counter += 1
            rt = f.get("resource_type") if f.get("resource_type") not in (None, "n/a") else (
                rec["resource_types"][0] if rec.get("resource_types") else "unknown")
            out.append(
                GroundedDriftExample(
                    id=f"aug_{counter:05d}",
                    policy_uid=policy_uid,
                    source_id=qid,
                    provider=Provider.AWS,
                    resource_type=rt,
                    direction=DriftDirection.INTRODUCE,
                    before_config=before,
                    after_config=after,
                    severity=severity,
                    risk_score=risk,
                    cwe=str(rec.get("cwe", "")),
                    category=rec.get("category", ""),
                    title=rec.get("title", ""),
                    rationale=rec.get("description", ""),
                    remediation=rec.get("remediation", ""),
                    reference_url=rec.get("reference_url", ""),
                    origin="corpus_scan",
                    split=split,
                )
            )
    logger.info("augmented_built", total=len(out), policies=len(per_policy))
    return out


# ── CLI ──────────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Augment the grounded dataset with real KICS findings")
    parser.add_argument("--scan", required=True, help="Path to KICS corpus findings JSON")
    parser.add_argument("--kb", default=str(_REPO_ROOT / "semantic-drift-detection/backend/grounding/kb/grounding_kb.json"))
    parser.add_argument("--base", default=str(_REPO_ROOT / "semantic-drift-detection/data/grounded_dataset"))
    parser.add_argument("--repo-root", default=str(_REPO_ROOT))
    parser.add_argument("--out", default=str(_REPO_ROOT / "semantic-drift-detection/data/grounded_dataset_augmented"))
    args = parser.parse_args(argv)

    base, pol_split = load_base_split(Path(args.base))
    augmented = build_augmented(Path(args.scan), Path(args.kb), Path(args.repo_root), pol_split)

    # leakage guard: drop augmented eval/test examples whose config appears in train
    train_cfgs = {e.after_config for e in base + augmented if e.split == "train"}
    train_cfgs |= {e.before_config for e in base + augmented if e.split == "train"}
    augmented = [e for e in augmented if not (e.split in ("eval", "test") and (e.after_config in train_cfgs))]

    merged = base + augmented
    counts = write_splits(merged, Path(args.out))
    stats = compute_stats(merged)
    (Path(args.out) / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    from collections import Counter
    base_sev = Counter(e.severity.value for e in base)
    aug_sev = Counter(e.severity.value for e in augmented)
    print("\n" + "=" * 60)
    print("  AUGMENTED DATASET BUILT (base + corpus scan)")
    print("=" * 60)
    print(f"  Base examples      : {len(base)}")
    print(f"  + Augmented (real) : {len(augmented)}")
    print(f"  = Total            : {len(merged)}")
    print(f"  By split           : {counts}")
    print(f"  Base severities    : {dict(base_sev)}")
    print(f"  Aug severities     : {dict(aug_sev)}")
    print(f"  Merged severities  : {stats['by_severity']}")
    print(f"  Train/Test leakage : {stats['leakage_train_test_shared_configs']}")
    print(f"  Output dir         : {args.out}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
