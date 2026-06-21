"""Unit tests for the Synthetic Dataset Generator — Phase 4."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from backend.datasets.generator import DriftScenarioGenerator, _build_scenario, _render_hcl
from backend.datasets.models import DriftScenario
from backend.datasets.templates import (
    ALL_TEMPLATES,
    AWS_EC2_INSTANCE,
    AWS_RDS,
    AWS_S3_BUCKET,
    AWS_SECURITY_GROUP,
    AZURE_NSG,
    AZURE_STORAGE,
    GCP_GCS_BUCKET,
    GCP_IAM,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def gen() -> DriftScenarioGenerator:
    return DriftScenarioGenerator(seed=42)


# ── Template registry ─────────────────────────────────────────────────────────

class TestTemplateRegistry:
    def test_all_templates_loaded(self):
        assert len(ALL_TEMPLATES) >= 14

    def test_all_providers_represented(self):
        providers = {t.provider for t in ALL_TEMPLATES}
        assert "aws" in providers
        assert "azure" in providers
        assert "gcp" in providers

    def test_each_template_has_mutations(self):
        for template in ALL_TEMPLATES:
            assert len(template.mutations) >= 1, (
                f"Template {template.resource_type} has no mutations"
            )

    def test_each_mutation_references_valid_variant(self):
        for template in ALL_TEMPLATES:
            for mutation in template.mutations:
                assert mutation.drifted_hcl_fn in template.drifted_variants, (
                    f"Mutation {mutation.drift_type} references missing variant "
                    f"'{mutation.drifted_hcl_fn}' in {template.resource_type}"
                )

    def test_each_template_has_resource_names(self):
        for template in ALL_TEMPLATES:
            assert len(template.resource_names) >= 2

    def test_severity_values_valid(self):
        valid = {"Critical", "High", "Medium", "Low"}
        for template in ALL_TEMPLATES:
            for mutation in template.mutations:
                assert mutation.severity in valid, (
                    f"Invalid severity '{mutation.severity}' in {mutation.drift_type}"
                )

    def test_all_providers_have_critical_severity(self):
        for provider in ("aws", "azure", "gcp"):
            provider_templates = [t for t in ALL_TEMPLATES if t.provider == provider]
            severities = {
                m.severity
                for t in provider_templates
                for m in t.mutations
            }
            assert "Critical" in severities, (
                f"Provider {provider} has no Critical severity mutations"
            )


# ── _render_hcl ───────────────────────────────────────────────────────────────

class TestRenderHcl:
    def test_substitutes_name(self):
        result = _render_hcl('resource "aws_s3_bucket" "{name}" {}', "logs")
        assert "{name}" not in result
        assert "logs" in result

    def test_multiple_substitutions(self):
        result = _render_hcl("bucket = {name}.id\n  name = {name}", "data")
        assert result.count("data") == 2
        assert "{name}" not in result

    def test_no_placeholder_unchanged(self):
        hcl = 'resource "aws_s3_bucket" "static" {}'
        assert _render_hcl(hcl, "ignored") == hcl


# ── _build_scenario ───────────────────────────────────────────────────────────

class TestBuildScenario:
    def test_returns_drift_scenario(self):
        mutation = AWS_S3_BUCKET.mutations[0]
        scenario = _build_scenario(
            "drift_0001", AWS_S3_BUCKET, "logs", mutation, "prod", False
        )
        assert isinstance(scenario, DriftScenario)

    def test_id_set(self):
        mutation = AWS_S3_BUCKET.mutations[0]
        scenario = _build_scenario(
            "drift_0042", AWS_S3_BUCKET, "logs", mutation, "prod", False
        )
        assert scenario.id == "drift_0042"

    def test_hcl_contains_resource_name(self):
        mutation = AWS_S3_BUCKET.mutations[0]
        scenario = _build_scenario(
            "drift_0001", AWS_S3_BUCKET, "assets", mutation, "prod", False
        )
        assert "assets" in scenario.original_config
        assert "assets" in scenario.drifted_config

    def test_provider_set(self):
        mutation = AWS_S3_BUCKET.mutations[0]
        scenario = _build_scenario(
            "drift_0001", AWS_S3_BUCKET, "logs", mutation, "prod", False
        )
        assert scenario.provider == "aws"

    def test_severity_from_mutation(self):
        mutation = AWS_S3_BUCKET.mutations[0]
        assert mutation.severity == "Critical"
        scenario = _build_scenario(
            "drift_0001", AWS_S3_BUCKET, "logs", mutation, "prod", False
        )
        assert scenario.severity == "Critical"

    def test_environment_stored(self):
        mutation = AWS_RDS.mutations[0]
        scenario = _build_scenario(
            "drift_0001", AWS_RDS, "primary", mutation, "staging", False
        )
        assert scenario.environment == "staging"

    def test_intentional_flag_stored(self):
        mutation = AWS_EC2_INSTANCE.mutations[0]
        scenario = _build_scenario(
            "drift_0001", AWS_EC2_INSTANCE, "web", mutation, "prod", True
        )
        assert scenario.intentional is True


# ── DriftScenarioGenerator ────────────────────────────────────────────────────

class TestDriftScenarioGenerator:
    def test_generate_returns_correct_count(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(100)
        assert len(scenarios) == 100

    def test_generate_1200(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(1200)
        assert len(scenarios) == 1200

    def test_all_ids_unique(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(200)
        ids = [s.id for s in scenarios]
        assert len(ids) == len(set(ids))

    def test_ids_sequential(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(10)
        assert scenarios[0].id == "drift_0001"
        assert scenarios[9].id == "drift_0010"

    def test_all_providers_present(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(200)
        providers = {s.provider for s in scenarios}
        assert "aws" in providers
        assert "azure" in providers
        assert "gcp" in providers

    def test_all_severity_levels_present(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(200)
        severities = {s.severity for s in scenarios}
        assert "Critical" in severities
        assert "High" in severities
        assert "Medium" in severities
        assert "Low" in severities

    def test_scenarios_have_non_empty_hcl(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(50)
        for s in scenarios:
            assert len(s.original_config) > 20
            assert len(s.drifted_config) > 20
            assert s.original_config != s.drifted_config

    def test_scenarios_have_explanations(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(50)
        for s in scenarios:
            assert len(s.explanation) > 30

    def test_scenarios_have_remediation(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(50)
        for s in scenarios:
            assert len(s.remediation_patch) > 20

    def test_reproducibility_with_same_seed(self):
        gen1 = DriftScenarioGenerator(seed=99)
        gen2 = DriftScenarioGenerator(seed=99)
        s1 = gen1.generate(50)
        s2 = gen2.generate(50)
        assert [s.id for s in s1] == [s.id for s in s2]
        assert [s.drift_type for s in s1] == [s.drift_type for s in s2]

    def test_different_seeds_produce_different_order(self):
        gen1 = DriftScenarioGenerator(seed=1)
        gen2 = DriftScenarioGenerator(seed=2)
        s1 = gen1.generate(100)
        s2 = gen2.generate(100)
        # Drift types should differ in ordering
        types1 = [s.drift_type for s in s1]
        types2 = [s.drift_type for s in s2]
        assert types1 != types2

    def test_oversample_when_count_exceeds_pool(self, gen: DriftScenarioGenerator):
        # Pool has ~130 unique combos; request 500 to force oversampling
        scenarios = gen.generate(500)
        assert len(scenarios) == 500

    def test_schema_valid_for_all_scenarios(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(100)
        valid_severities = {"Critical", "High", "Medium", "Low"}
        valid_providers = {"aws", "azure", "gcp"}
        for s in scenarios:
            assert s.severity in valid_severities
            assert s.provider in valid_providers
            assert s.id.startswith("drift_")
            assert len(s.resource_type) > 0
            assert len(s.field_changed) > 0


# ── Split ──────────────────────────────────────────────────────────────────────

class TestSplit:
    def test_split_totals_match_input(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(1000)
        train, eval_, test = gen.split(scenarios)
        assert len(train) + len(eval_) + len(test) == 1000

    def test_train_ratio_approx_80(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(1000)
        train, eval_, test = gen.split(scenarios)
        ratio = len(train) / len(scenarios)
        assert 0.75 <= ratio <= 0.85

    def test_eval_ratio_approx_10(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(1000)
        train, eval_, test = gen.split(scenarios)
        ratio = len(eval_) / len(scenarios)
        assert 0.08 <= ratio <= 0.12

    def test_test_ratio_approx_10(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(1000)
        train, eval_, test = gen.split(scenarios)
        ratio = len(test) / len(scenarios)
        assert 0.05 <= ratio <= 0.15

    def test_no_overlap_between_splits(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(300)
        train, eval_, test = gen.split(scenarios)
        train_ids = {s.id for s in train}
        eval_ids = {s.id for s in eval_}
        test_ids = {s.id for s in test}
        assert train_ids.isdisjoint(eval_ids)
        assert train_ids.isdisjoint(test_ids)
        assert eval_ids.isdisjoint(test_ids)

    def test_all_splits_have_multiple_severities(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(500)
        train, eval_, test = gen.split(scenarios)
        for split in (train, eval_, test):
            severities = {s.severity for s in split}
            assert len(severities) >= 2, "Each split should have multiple severity levels"

    def test_custom_ratios(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(100)
        train, eval_, test = gen.split(scenarios, train_ratio=0.70, eval_ratio=0.15)
        assert len(train) + len(eval_) + len(test) == 100
        assert len(train) / 100 >= 0.65


# ── Save / JSONL ──────────────────────────────────────────────────────────────

class TestSaveJsonl:
    def test_save_creates_file(self, gen: DriftScenarioGenerator, tmp_path: Path):
        scenarios = gen.generate(10)
        out = gen.save(scenarios, tmp_path, "test.jsonl")
        assert out.exists()

    def test_saved_lines_count(self, gen: DriftScenarioGenerator, tmp_path: Path):
        scenarios = gen.generate(50)
        out = gen.save(scenarios, tmp_path, "test.jsonl")
        lines = out.read_text().strip().splitlines()
        assert len(lines) == 50

    def test_each_line_valid_json(self, gen: DriftScenarioGenerator, tmp_path: Path):
        scenarios = gen.generate(20)
        out = gen.save(scenarios, tmp_path, "test.jsonl")
        for line in out.read_text().strip().splitlines():
            data = json.loads(line)
            assert "id" in data
            assert "severity" in data
            assert "provider" in data

    def test_saved_schema_matches_model(self, gen: DriftScenarioGenerator, tmp_path: Path):
        scenarios = gen.generate(5)
        out = gen.save(scenarios, tmp_path, "test.jsonl")
        for line in out.read_text().strip().splitlines():
            data = json.loads(line)
            reconstructed = DriftScenario(**data)
            assert reconstructed.id.startswith("drift_")

    def test_creates_output_directory(self, gen: DriftScenarioGenerator, tmp_path: Path):
        nested = tmp_path / "a" / "b" / "c"
        scenarios = gen.generate(5)
        gen.save(scenarios, nested, "out.jsonl")
        assert (nested / "out.jsonl").exists()


# ── Distribution summary ──────────────────────────────────────────────────────

class TestDistributionSummary:
    def test_summary_has_all_keys(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(100)
        summary = gen.distribution_summary(scenarios)
        assert "total" in summary
        assert "by_severity" in summary
        assert "by_provider" in summary
        assert "by_drift_type" in summary
        assert "by_environment" in summary
        assert "intentional_count" in summary

    def test_total_matches(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(100)
        summary = gen.distribution_summary(scenarios)
        assert summary["total"] == 100

    def test_severity_counts_sum_to_total(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(200)
        summary = gen.distribution_summary(scenarios)
        assert sum(summary["by_severity"].values()) == 200

    def test_provider_counts_sum_to_total(self, gen: DriftScenarioGenerator):
        scenarios = gen.generate(200)
        summary = gen.distribution_summary(scenarios)
        assert sum(summary["by_provider"].values()) == 200


# ── CLI integration ───────────────────────────────────────────────────────────

class TestCLI:
    def test_cli_produces_three_files(self, tmp_path: Path):
        from backend.datasets.generator import main
        main(["--count", "120", "--output", str(tmp_path), "--seed", "1"])
        assert (tmp_path / "train.jsonl").exists()
        assert (tmp_path / "eval.jsonl").exists()
        assert (tmp_path / "test.jsonl").exists()

    def test_cli_total_lines_match_count(self, tmp_path: Path):
        from backend.datasets.generator import main
        main(["--count", "100", "--output", str(tmp_path), "--seed", "7"])
        n_train = len((tmp_path / "train.jsonl").read_text().strip().splitlines())
        n_eval = len((tmp_path / "eval.jsonl").read_text().strip().splitlines())
        n_test = len((tmp_path / "test.jsonl").read_text().strip().splitlines())
        assert n_train + n_eval + n_test == 100

    def test_cli_default_1200_count(self, tmp_path: Path):
        from backend.datasets.generator import main
        main(["--count", "1200", "--output", str(tmp_path)])
        n_train = len((tmp_path / "train.jsonl").read_text().strip().splitlines())
        n_eval = len((tmp_path / "eval.jsonl").read_text().strip().splitlines())
        n_test = len((tmp_path / "test.jsonl").read_text().strip().splitlines())
        assert n_train + n_eval + n_test == 1200
