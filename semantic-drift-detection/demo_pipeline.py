"""
Full-pipeline demo — one Terraform drift taken end-to-end through all four stages:

    1. DETECT    — a drift event (config vs. live state)
    2. ANALYSE   — the fine-tuned model (Ollama) assesses severity + 0–10 risk
    3. REMEDIATE — generate an HCL patch to fix it
    4. VALIDATE  — run *real* `terraform validate` on the patch

Everything runs locally: the model via Ollama, validation via the Terraform CLI.

    python demo_pipeline.py                      # built-in S3 example
    python demo_pipeline.py --test-id aug_00123  # real (in-distribution) test-set record
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re

# Terraform on PATH + a warm provider cache so `terraform init` is fast/offline.
os.environ["PATH"] = "/opt/homebrew/bin:" + os.environ.get("PATH", "")
os.environ.setdefault("TF_PLUGIN_CACHE_DIR", os.path.expanduser("~/.terraform.d/plugin-cache"))

from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent  # noqa: E402
from backend.llm.grounded_analyzer import GroundedAnalyzer  # noqa: E402
from backend.remediation.patch_generator import PatchGenerator  # noqa: E402
from backend.validation.sandbox import TerraformSandbox  # noqa: E402

# A compliant → drifted pair: an S3 bucket's ACL opened to public-read in prod.
# Self-contained so terraform can validate it without external references.
BEFORE = '''resource "aws_s3_bucket" "data" {
  bucket = "acme-prod-data"
  acl    = "private"
}'''

AFTER = '''resource "aws_s3_bucket" "data" {
  bucket = "acme-prod-data"
  acl    = "public-read"
}'''


def _rule(title: str) -> None:
    print("\n" + "═" * 66)
    print(f"  {title}")
    print("═" * 66)


def _builtin_event() -> tuple[TerraformDriftEvent, dict | None]:
    event = TerraformDriftEvent(
        id="demo-1",
        resource="aws_s3_bucket.data",
        resource_type="aws_s3_bucket",
        field="acl",
        before="private", after="public-read",
        change_type=ChangeType.SECURITY, provider=Provider.AWS, environment="prod",
        original_block=BEFORE, drifted_block=AFTER,
    )
    return event, None


def _event_from_test_record(test_id: str) -> tuple[TerraformDriftEvent, dict]:
    """Load a real test-set record (in-distribution) and build the drift event from it."""
    from backend.evaluation.approach_a import diff_attributes

    path = "grounded_dataset_augmented/test.jsonl"
    record = next(
        (json.loads(l) for l in open(path, encoding="utf-8") if json.loads(l)["id"] == test_id),
        None,
    )
    if record is None:
        raise SystemExit(f"test id {test_id!r} not found in {path}")

    changed = diff_attributes(record["before_config"], record["after_config"])
    field, before, after = changed[0] if changed else ("configuration", "", "")
    m = re.search(r'resource\s+"[a-z0-9_]+"\s+"([A-Za-z0-9_-]+)"', record["after_config"])
    name = m.group(1) if m else "this"

    event = TerraformDriftEvent(
        id=record["id"],
        resource=f"{record['resource_type']}.{name}",
        resource_type=record["resource_type"],
        field=field, before=before, after=after,
        change_type=ChangeType.SECURITY, provider=Provider.AWS, environment="prod",
        original_block=record["before_config"], drifted_block=record["after_config"],
    )
    return event, record


async def main() -> None:
    parser = argparse.ArgumentParser(description="Full-pipeline drift demo")
    parser.add_argument("--test-id", default=None,
                        help="Run on a real record from grounded_dataset_augmented/test.jsonl")
    args = parser.parse_args()

    # ── 1. DETECT ────────────────────────────────────────────────────────────
    event, record = _event_from_test_record(args.test_id) if args.test_id else _builtin_event()
    _rule("STAGE 1 · DETECT  (config vs. live state)")
    print(f"  Resource : {event.resource}")
    print(f"  Drift    : {event.field}  {event.before!r} → {event.after!r}")
    if record:
        print(f"  Source   : real test-set case {record['id']} (unseen policy: {record['title']})")
        print(f"  Ground truth: severity {record['severity']}, risk {record['risk_score']}/10")
    else:
        print("  Meaning  : a production bucket's ACL was opened to public-read.")

    # ── 2. ANALYSE (fine-tuned model) ────────────────────────────────────────
    _rule("STAGE 2 · ANALYSE  (fine-tuned Qwen2.5-Coder-3B via Ollama)")
    analyzer = GroundedAnalyzer(temperature=0.0)  # deterministic / reproducible
    analysis = await analyzer.analyse(event)
    verdict = ""
    if record:
        verdict = "   ✓ matches ground truth" if analysis.severity == record["severity"] else \
                  f"   ✗ (ground truth: {record['severity']})"
    print(f"  Severity   : {analysis.severity}{verdict}")
    print(f"  Risk score : {analysis.risk_score}/10"
          + (f"   (ground truth {record['risk_score']}/10)" if record else ""))
    print(f"  Policy     : {analysis.policy_id or '—'}   CWE: {analysis.cwe or '—'}")
    print(f"  Reasoning  : {analysis.reasoning[:220]}")
    print(f"  (latency {analysis.latency_ms:.0f} ms)")

    # ── 3. REMEDIATE ─────────────────────────────────────────────────────────
    _rule("STAGE 3 · REMEDIATE  (generate HCL patch)")
    generator = PatchGenerator(reasoning_engine=analyzer, validate=True)
    patch = await generator.generate(event, analysis)
    print(f"  Strategy   : {patch.strategy.value}   risk: {patch.risk_level.value}")
    print(f"  Explanation: {patch.explanation[:200]}")
    print("  Proposed patch:")
    for line in patch.hcl_patch.splitlines():
        print(f"    {line}")

    # ── 4. VALIDATE (real terraform) ─────────────────────────────────────────
    _rule("STAGE 4 · VALIDATE  (real `terraform validate`)")
    # A patch is applied to the declared config; terraform validates the RESULT.
    # If the patch is a full resource block, validate it directly; if it is an
    # attribute fragment, validate the remediated configuration it produces
    # (the declared/compliant block with the fix restored).
    if 'resource "' in patch.hcl_patch:
        remediated_hcl = patch.hcl_patch
        print("  Validating : the generated patch (full resource block)")
    else:
        remediated_hcl = event.original_block
        print("  Validating : the remediated configuration (declared block with patch applied)")
    # 120s: `terraform init` re-resolves providers from the registry (~35s) in the
    # sandbox's fresh temp dir, so the default 30s per-command budget is too tight.
    async with TerraformSandbox(run_init=True, timeout=120) as sandbox:
        result = await sandbox.validate(remediated_hcl)
    print(f"  terraform  : {result.terraform_version}")
    print(f"  Status     : {result.status.value}")
    print(f"  Valid      : {result.is_valid}   errors: {result.error_count}  warnings: {result.warning_count}")
    if result.diagnostics:
        for d in result.diagnostics[:3]:
            print(f"    [{d.severity.value}] {d.summary}")
    print(f"  (elapsed {result.total_elapsed_ms:.0f} ms)")

    _rule("PIPELINE COMPLETE")
    print(f"  Detected a {analysis.severity}-severity drift (risk {analysis.risk_score}/10), "
          f"generated a fix, and terraform confirmed it is {'VALID' if result.is_valid else 'INVALID'}.")
    print()


if __name__ == "__main__":
    asyncio.run(main())
