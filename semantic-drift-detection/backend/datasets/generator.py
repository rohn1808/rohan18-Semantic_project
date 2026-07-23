"""
Synthetic Drift Dataset Generator — Phase 4.

Generates labeled Terraform drift scenarios by applying mutation functions
to base HCL templates across AWS, Azure, and GCP resource types.

Output: JSONL files split into train (80%) / eval (10%) / test (10%).

Usage
-----
python -m backend.datasets.generator --count 1200 --output data/synthetic_dataset/
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

from backend.datasets.models import DriftScenario
from backend.datasets.templates import ALL_TEMPLATES, MutationDef, ResourceTemplate
from backend.utils.logger import get_logger

logger = get_logger(__name__)

# Reproducible generation across runs
_DEFAULT_SEED = 42

# Environment pool — weighted toward prod to reflect realistic data
_ENVIRONMENTS = ["prod"] * 6 + ["staging"] * 3 + ["dev"] * 1

# Intentional drift: ~15% of scenarios marked as deliberate
_INTENTIONAL_PROBABILITY = 0.15


def _render_hcl(template: str, name: str) -> str:
    """Substitute {name} placeholder in HCL template strings."""
    return template.replace("{name}", name)


def _build_scenario(
    scenario_id: str,
    template: ResourceTemplate,
    resource_name: str,
    mutation: MutationDef,
    environment: str,
    intentional: bool,
) -> DriftScenario:
    original_hcl = _render_hcl(template.base_hcl, resource_name)
    drifted_hcl = _render_hcl(
        template.drifted_variants[mutation.drifted_hcl_fn], resource_name
    )
    remediation = _render_hcl(mutation.remediation_patch, resource_name)

    return DriftScenario(
        id=scenario_id,
        provider=template.provider,
        resource_type=template.resource_type,
        resource_name=resource_name,
        drift_type=mutation.drift_type,
        field_changed=mutation.field_changed,
        original_config=original_hcl,
        drifted_config=drifted_hcl,
        severity=mutation.severity,
        explanation=mutation.explanation,
        remediation_patch=remediation,
        before_value=mutation.before_value,
        after_value=mutation.after_value,
        environment=environment,
        intentional=intentional,
        tags=mutation.tags,
    )


class DriftScenarioGenerator:
    """
    Generates synthetic Terraform drift scenarios from the template registry.

    Scenarios are produced by the Cartesian product of:
      templates × mutations × resource_names × environments

    When the requested count exceeds the unique product, scenarios are
    recycled with different random seeds to vary the environment and
    intentionality label — producing realistic distributional variety.
    """

    def __init__(self, seed: int = _DEFAULT_SEED) -> None:
        self._rng = random.Random(seed)
        self._templates = ALL_TEMPLATES

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate(self, count: int) -> list[DriftScenario]:
        """Generate `count` labeled drift scenarios."""
        pool = self._build_pool()
        logger.info("pool_built", pool_size=len(pool), requested=count)

        if count <= len(pool):
            selected = self._rng.sample(pool, count)
        else:
            # Repeat pool with different env/intentional values
            selected = self._oversample(pool, count)

        # Assign final sequential IDs
        scenarios = []
        for idx, item in enumerate(selected, start=1):
            env = self._rng.choice(_ENVIRONMENTS)
            intentional = self._rng.random() < _INTENTIONAL_PROBABILITY
            scenario = _build_scenario(
                scenario_id=f"drift_{idx:04d}",
                template=item["template"],
                resource_name=item["resource_name"],
                mutation=item["mutation"],
                environment=env,
                intentional=intentional,
            )
            scenarios.append(scenario)

        logger.info("generation_complete", count=len(scenarios))
        return scenarios

    def split(
        self,
        scenarios: list[DriftScenario],
        train_ratio: float = 0.80,
        eval_ratio: float = 0.10,
    ) -> tuple[list[DriftScenario], list[DriftScenario], list[DriftScenario]]:
        """Split scenarios into train / eval / test with stratified severity."""
        # Group by severity to stratify
        by_severity: dict[str, list[DriftScenario]] = {}
        for s in scenarios:
            by_severity.setdefault(s.severity, []).append(s)

        train, eval_, test = [], [], []
        for sev_group in by_severity.values():
            self._rng.shuffle(sev_group)
            n = len(sev_group)
            n_train = math.floor(n * train_ratio)
            n_eval = math.floor(n * eval_ratio)
            train.extend(sev_group[:n_train])
            eval_.extend(sev_group[n_train : n_train + n_eval])
            test.extend(sev_group[n_train + n_eval :])

        self._rng.shuffle(train)
        self._rng.shuffle(eval_)
        self._rng.shuffle(test)
        return train, eval_, test

    def save(
        self,
        scenarios: list[DriftScenario],
        path: str | Path,
        filename: str,
    ) -> Path:
        """Write a list of scenarios to a JSONL file."""
        output_dir = Path(path)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / filename
        with out_path.open("w", encoding="utf-8") as fh:
            for s in scenarios:
                fh.write(s.model_dump_json() + "\n")
        logger.info("saved", path=str(out_path), count=len(scenarios))
        return out_path

    def distribution_summary(self, scenarios: list[DriftScenario]) -> dict:
        """Return distribution counts for logging and the exploration notebook."""
        return {
            "total": len(scenarios),
            "by_severity": dict(Counter(s.severity for s in scenarios)),
            "by_provider": dict(Counter(s.provider for s in scenarios)),
            "by_drift_type": dict(Counter(s.drift_type for s in scenarios)),
            "by_environment": dict(Counter(s.environment for s in scenarios)),
            "intentional_count": sum(1 for s in scenarios if s.intentional),
        }

    # ── Internal ───────────────────────────────────────────────────────────────

    def _build_pool(self) -> list[dict]:
        """Build all unique (template, resource_name, mutation) combinations."""
        pool = []
        for template in self._templates:
            for mutation in template.mutations:
                for name in template.resource_names:
                    pool.append(
                        {
                            "template": template,
                            "resource_name": name,
                            "mutation": mutation,
                        }
                    )
        return pool

    def _oversample(self, pool: list[dict], count: int) -> list[dict]:
        """Repeat pool until we have enough entries."""
        result = []
        while len(result) < count:
            shuffled = pool.copy()
            self._rng.shuffle(shuffled)
            result.extend(shuffled)
        return result[:count]


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Terraform drift scenarios"
    )
    parser.add_argument(
        "--count", type=int, default=1200, help="Total number of scenarios (default: 1200)"
    )
    parser.add_argument(
        "--output", type=str, default="data/synthetic_dataset/", help="Output directory"
    )
    parser.add_argument(
        "--seed", type=int, default=_DEFAULT_SEED, help="Random seed"
    )
    parser.add_argument(
        "--train-ratio", type=float, default=0.80, help="Train split ratio"
    )
    parser.add_argument(
        "--eval-ratio", type=float, default=0.10, help="Eval split ratio"
    )
    args = parser.parse_args(argv)

    generator = DriftScenarioGenerator(seed=args.seed)
    scenarios = generator.generate(args.count)

    train, eval_, test = generator.split(
        scenarios, train_ratio=args.train_ratio, eval_ratio=args.eval_ratio
    )

    generator.save(train, args.output, "train.jsonl")
    generator.save(eval_, args.output, "eval.jsonl")
    generator.save(test, args.output, "test.jsonl")

    summary = generator.distribution_summary(scenarios)

    print("\n" + "=" * 60)
    print("  Synthetic Dataset Generation Complete")
    print("=" * 60)
    print(f"  Total scenarios : {summary['total']}")
    print(f"  Train           : {len(train)}")
    print(f"  Eval            : {len(eval_)}")
    print(f"  Test            : {len(test)}")
    print()
    print("  Severity distribution:")
    for sev, cnt in sorted(summary["by_severity"].items()):
        pct = cnt / summary["total"] * 100
        print(f"    {sev:<10} {cnt:>5}  ({pct:.1f}%)")
    print()
    print("  Provider distribution:")
    for prov, cnt in sorted(summary["by_provider"].items()):
        print(f"    {prov:<8} {cnt:>5}")
    print()
    print("  Top drift types:")
    sorted_types = sorted(
        summary["by_drift_type"].items(), key=lambda x: x[1], reverse=True
    )
    for dtype, cnt in sorted_types[:8]:
        print(f"    {dtype:<40} {cnt:>4}")
    print(f"\n  Intentional drifts: {summary['intentional_count']}")
    print(f"  Output directory  : {args.output}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
