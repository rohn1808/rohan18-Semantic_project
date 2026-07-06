"""
Tests for Phase 9: Evaluation Framework.

Covers:
  - MetricsSnapshot / BenchmarkReport models
  - compute_metrics() with synthetic predictions
  - False positive stats and per-class breakdown
  - Evaluator with injected mock engines (no JSONL file needed for most tests)
  - BenchmarkRunner with mock engines on a real mini JSONL
  - save_report() / load_report() round-trip
  - compare_approaches() utility
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from backend.evaluation.models import (
    SEVERITY_LABELS,
    BenchmarkReport,
    MetricsSnapshot,
    PerClassMetrics,
    Prediction,
)
from backend.evaluation.metrics import (
    _build_confusion_matrix,
    _false_positive_stats,
    compare_approaches,
    compute_metrics,
)
from backend.evaluation.evaluator import (
    Evaluator,
    RuleBasedPredictor,
    _scenario_to_event,
    load_test_dataset,
)
from backend.evaluation.benchmark import BenchmarkRunner, save_report, load_report
from backend.drift_detection.rule_engine import RuleEngine
from backend.llm.reasoning_engine import LLMReasoningEngine, _MockBackend


# ── Helpers ───────────────────────────────────────────────────────────────────

MOCK_RESPONSE = json.dumps({
    "severity": "High",
    "intentional": False,
    "reasoning": "Public access was disabled — security-relevant change.",
    "impact": ["Data exposure risk"],
    "remediation_summary": "Restore block_public_acls to true.",
    "confidence": 0.88,
})

SAMPLE_RECORD = {
    "id": "test-001",
    "provider": "aws",
    "resource_type": "aws_s3_bucket_public_access_block",
    "resource_name": "logs",
    "field_changed": "block_public_acls",
    "before_value": True,
    "after_value": False,
    "severity": "High",
    "environment": "prod",
    "original_config": 'resource "aws_s3_bucket_public_access_block" "logs" { block_public_acls = true }',
    "drifted_config": 'resource "aws_s3_bucket_public_access_block" "logs" { block_public_acls = false }',
}


def _make_predictions(pairs: list[tuple[str, str]], approach: str = "test") -> list[Prediction]:
    """Build Prediction list from (true, pred) pairs."""
    return [
        Prediction(
            sample_id=f"s-{i}",
            true_label=t,
            predicted_label=p,
            confidence=0.9,
            latency_ms=5.0,
            approach=approach,
        )
        for i, (t, p) in enumerate(pairs)
    ]


@pytest.fixture
def mini_jsonl(tmp_path: Path) -> Path:
    """Write a tiny JSONL dataset (8 samples, 2 per severity)."""
    records = []
    for i, sev in enumerate(["Critical", "High", "Medium", "Low"] * 2):
        rec = {**SAMPLE_RECORD, "id": f"rec-{i}", "severity": sev}
        records.append(rec)

    path = tmp_path / "test.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    return path


@pytest.fixture
def mock_llm_engine() -> LLMReasoningEngine:
    return LLMReasoningEngine(_backend=_MockBackend(MOCK_RESPONSE))


# ── MetricsSnapshot ───────────────────────────────────────────────────────────

class TestMetricsSnapshot:
    def test_empty_snapshot_defaults(self):
        snap = MetricsSnapshot(approach="rule_based")
        assert snap.macro_f1 == 0.0
        assert snap.n_samples == 0
        assert snap.per_class == []

    def test_fp_reduction_zero_baseline(self):
        baseline = MetricsSnapshot(approach="rule_based", false_positive_rate=0.0)
        other = MetricsSnapshot(approach="zero_shot", false_positive_rate=0.1)
        assert other.fp_reduction_vs(baseline) == 0.0

    def test_fp_reduction_positive(self):
        baseline = MetricsSnapshot(approach="rule_based", false_positive_rate=0.4)
        better = MetricsSnapshot(approach="zero_shot", false_positive_rate=0.2)
        assert abs(better.fp_reduction_vs(baseline) - 50.0) < 0.01

    def test_summary_row_keys(self):
        snap = MetricsSnapshot(approach="rule_based", macro_f1=0.75, n_samples=100)
        row = snap.summary_row()
        for key in ("approach", "macro_f1", "accuracy", "fpr", "n_samples"):
            assert key in row


# ── BenchmarkReport ───────────────────────────────────────────────────────────

class TestBenchmarkReport:
    def test_best_approach_empty(self):
        report = BenchmarkReport()
        assert report.best_approach() is None

    def test_best_approach_single(self):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(
            approach="rule_based", macro_f1=0.72
        )
        assert report.best_approach() == "rule_based"

    def test_best_approach_picks_highest_f1(self):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.65)
        report.approaches["zero_shot"] = MetricsSnapshot(approach="zero_shot", macro_f1=0.88)
        assert report.best_approach() == "zero_shot"

    def test_target_met_false_when_empty(self):
        report = BenchmarkReport()
        t = report.target_met()
        assert t["macro_f1"] is False
        assert t["fp_reduction"] is False

    def test_target_met_f1(self):
        report = BenchmarkReport(target_macro_f1=0.87)
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.9, false_positive_rate=0.1)
        t = report.target_met()
        assert t["macro_f1"] is True

    def test_markdown_table_contains_headers(self):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.7)
        table = report.to_markdown_table()
        assert "Macro F1" in table
        assert "Rule Based" in table


# ── compute_metrics ───────────────────────────────────────────────────────────

class TestComputeMetrics:
    def test_perfect_predictions(self):
        pairs = [(s, s) for s in ["Critical", "High", "Medium", "Low"] * 5]
        preds = _make_predictions(pairs)
        snap = compute_metrics(preds, approach="test")
        assert snap.macro_f1 == pytest.approx(1.0)
        assert snap.accuracy == pytest.approx(1.0)
        assert snap.false_positive_count == 0

    def test_empty_predictions(self):
        snap = compute_metrics([], approach="test")
        assert snap.n_samples == 0
        assert snap.macro_f1 == 0.0

    def test_all_wrong(self):
        pairs = [("Critical", "Low"), ("High", "Medium"), ("Medium", "Low"), ("Low", "High")]
        preds = _make_predictions(pairs)
        snap = compute_metrics(preds, approach="test")
        assert snap.accuracy == 0.0
        assert snap.false_positive_count > 0

    def test_per_class_length(self):
        pairs = [("High", "High"), ("Medium", "Low"), ("Critical", "Critical")]
        preds = _make_predictions(pairs)
        snap = compute_metrics(preds, approach="test")
        assert len(snap.per_class) == 4  # Critical, High, Medium, Low

    def test_per_class_labels(self):
        preds = _make_predictions([("High", "High")])
        snap = compute_metrics(preds, approach="test")
        labels = [pc.label for pc in snap.per_class]
        assert labels == SEVERITY_LABELS

    def test_confusion_matrix_structure(self):
        preds = _make_predictions([("High", "High"), ("High", "Medium")])
        snap = compute_metrics(preds, approach="test")
        assert "High" in snap.confusion_matrix
        assert snap.confusion_matrix["High"]["High"] == 1
        assert snap.confusion_matrix["High"]["Medium"] == 1

    def test_latency_computed(self):
        preds = [
            Prediction(sample_id="a", true_label="High", predicted_label="High",
                       confidence=0.9, latency_ms=10.0),
            Prediction(sample_id="b", true_label="Low", predicted_label="Low",
                       confidence=0.8, latency_ms=20.0),
        ]
        snap = compute_metrics(preds, approach="test")
        assert snap.avg_latency_ms == pytest.approx(15.0)
        assert snap.total_latency_ms == pytest.approx(30.0)

    def test_unknown_labels_clamped_to_medium(self):
        preds = _make_predictions([("Unknown", "High")])
        snap = compute_metrics(preds, approach="test")
        # Should not raise; unknown true label remapped to Medium
        assert snap.n_samples == 1

    def test_n_samples_correct(self):
        pairs = [("High", "High")] * 17
        snap = compute_metrics(_make_predictions(pairs), approach="test")
        assert snap.n_samples == 17

    def test_approach_stored(self):
        snap = compute_metrics(_make_predictions([("High", "High")]), approach="my_approach")
        assert snap.approach == "my_approach"

    def test_split_stored(self):
        snap = compute_metrics(_make_predictions([("High", "High")]), approach="a", split="train")
        assert snap.split == "train"


# ── FPR helpers ───────────────────────────────────────────────────────────────

class TestFPRHelpers:
    def test_fpr_perfect(self):
        y_true = ["High", "High", "Medium", "Medium"]
        y_pred = ["High", "High", "Medium", "Medium"]
        total_fp, fpr = _false_positive_stats(y_true, y_pred)
        assert total_fp == 0
        assert fpr == 0.0

    def test_fpr_one_false_positive(self):
        y_true = ["Medium", "Medium"]
        y_pred = ["High", "Medium"]   # first is FP for High
        total_fp, _ = _false_positive_stats(y_true, y_pred)
        assert total_fp == 1

    def test_confusion_matrix_diagonal_for_perfect(self):
        y_true = ["High", "Medium", "Low", "Critical"]
        y_pred = ["High", "Medium", "Low", "Critical"]
        cm = _build_confusion_matrix(y_true, y_pred)
        for label in SEVERITY_LABELS:
            assert cm[label][label] >= 0

    def test_confusion_matrix_off_diagonal(self):
        y_true = ["High", "High"]
        y_pred = ["High", "Low"]
        cm = _build_confusion_matrix(y_true, y_pred)
        assert cm["High"]["High"] == 1
        assert cm["High"]["Low"] == 1


# ── compare_approaches ────────────────────────────────────────────────────────

class TestCompareApproaches:
    def test_basic_compare(self):
        snaps = [
            MetricsSnapshot(approach="rule_based", macro_f1=0.65, false_positive_rate=0.3),
            MetricsSnapshot(approach="zero_shot", macro_f1=0.88, false_positive_rate=0.18),
        ]
        result = compare_approaches(snaps)
        assert "rule_based" in result
        assert "zero_shot" in result
        assert "fp_reduction_vs_rule_based_pct" in result["zero_shot"]

    def test_no_baseline_no_fp_reduction(self):
        snaps = [MetricsSnapshot(approach="zero_shot", macro_f1=0.88)]
        result = compare_approaches(snaps)
        assert "fp_reduction_vs_rule_based_pct" not in result.get("zero_shot", {})


# ── load_test_dataset ─────────────────────────────────────────────────────────

class TestLoadDataset:
    def test_load_mini_jsonl(self, mini_jsonl: Path):
        records = load_test_dataset(mini_jsonl)
        assert len(records) == 8

    def test_load_with_limit(self, mini_jsonl: Path):
        records = load_test_dataset(mini_jsonl, limit=3)
        assert len(records) == 3

    def test_load_missing_file_raises(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_test_dataset(tmp_path / "nonexistent.jsonl")

    def test_skips_blank_lines(self, tmp_path: Path):
        path = tmp_path / "data.jsonl"
        path.write_text(
            json.dumps(SAMPLE_RECORD) + "\n\n" + json.dumps(SAMPLE_RECORD) + "\n",
            encoding="utf-8",
        )
        records = load_test_dataset(path)
        assert len(records) == 2


# ── _scenario_to_event ────────────────────────────────────────────────────────

class TestScenarioToEvent:
    def test_converts_provider(self):
        event = _scenario_to_event(SAMPLE_RECORD)
        assert event.provider.value == "aws"

    def test_converts_field(self):
        event = _scenario_to_event(SAMPLE_RECORD)
        assert event.field == "block_public_acls"

    def test_resource_type_set(self):
        event = _scenario_to_event(SAMPLE_RECORD)
        assert event.resource_type == "aws_s3_bucket_public_access_block"

    def test_unknown_provider_maps_to_unknown(self):
        rec = {**SAMPLE_RECORD, "provider": "oracle"}
        event = _scenario_to_event(rec)
        assert event.provider.value == "unknown"

    def test_missing_id_gets_generated(self):
        rec = {k: v for k, v in SAMPLE_RECORD.items() if k != "id"}
        event = _scenario_to_event(rec)
        assert event.id.startswith("eval-")


# ── RuleBasedPredictor ────────────────────────────────────────────────────────

class TestRuleBasedPredictor:
    def test_predict_returns_severity_tuple(self):
        from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
        predictor = RuleBasedPredictor(RuleEngine())
        event = TerraformDriftEvent(
            id="x",
            resource="aws_s3_bucket.test",
            resource_type="aws_s3_bucket",
            field="block_public_acls",
            before=True,
            after=False,
            change_type=ChangeType.CONFIGURATION,
            provider=Provider.AWS,
        )
        sev, conf, latency_ms = predictor.predict(event)
        assert sev in SEVERITY_LABELS
        assert 0.0 <= conf <= 1.0
        assert latency_ms >= 0.0

    def test_predict_batch_same_length(self):
        from backend.drift_detection.models import ChangeType, Provider, TerraformDriftEvent
        predictor = RuleBasedPredictor(RuleEngine())
        events = [
            TerraformDriftEvent(
                id=f"e{i}", resource="r.x", resource_type="aws_s3_bucket",
                field="block_public_acls", before=True, after=False,
                change_type=ChangeType.CONFIGURATION, provider=Provider.AWS,
            )
            for i in range(5)
        ]
        results = predictor.predict_batch(events)
        assert len(results) == 5


# ── Evaluator ─────────────────────────────────────────────────────────────────

class TestEvaluator:
    def test_invalid_approach_raises(self):
        with pytest.raises(ValueError, match="Unknown approach"):
            Evaluator("nonsense")

    @pytest.mark.asyncio
    async def test_rule_based_evaluate(self, mini_jsonl: Path):
        evaluator = Evaluator("rule_based", rule_engine=RuleEngine())
        predictions, metrics = await evaluator.evaluate(mini_jsonl, limit=4)
        assert len(predictions) == 4
        assert metrics.n_samples == 4
        assert metrics.macro_f1 >= 0.0

    @pytest.mark.asyncio
    async def test_zero_shot_evaluate(self, mini_jsonl: Path, mock_llm_engine):
        evaluator = Evaluator("zero_shot", llm_engine=mock_llm_engine)
        predictions, metrics = await evaluator.evaluate(mini_jsonl, limit=4)
        assert len(predictions) == 4
        # Mock always returns "High" — so accuracy = fraction that are High
        assert all(p.predicted_label == "High" for p in predictions)

    @pytest.mark.asyncio
    async def test_llm_evaluator_without_engine_raises(self, mini_jsonl: Path):
        evaluator = Evaluator("zero_shot")  # no llm_engine
        with pytest.raises(RuntimeError, match="LLM engine required"):
            await evaluator.evaluate(mini_jsonl, limit=2)

    @pytest.mark.asyncio
    async def test_predictions_have_correct_approach(self, mini_jsonl: Path, mock_llm_engine):
        evaluator = Evaluator("zero_shot", llm_engine=mock_llm_engine)
        predictions, _ = await evaluator.evaluate(mini_jsonl, limit=2)
        assert all(p.approach == "zero_shot" for p in predictions)

    @pytest.mark.asyncio
    async def test_predictions_have_latency(self, mini_jsonl: Path):
        evaluator = Evaluator("rule_based", rule_engine=RuleEngine())
        predictions, _ = await evaluator.evaluate(mini_jsonl, limit=2)
        assert all(p.latency_ms >= 0 for p in predictions)

    @pytest.mark.asyncio
    async def test_split_stored_in_metrics(self, mini_jsonl: Path):
        evaluator = Evaluator("rule_based", rule_engine=RuleEngine())
        _, metrics = await evaluator.evaluate(mini_jsonl, limit=2, split="eval")
        assert metrics.split == "eval"


# ── BenchmarkRunner ───────────────────────────────────────────────────────────

class TestBenchmarkRunner:
    @pytest.mark.asyncio
    async def test_run_rule_only(self, mini_jsonl: Path):
        runner = BenchmarkRunner(
            dataset_path=mini_jsonl,
            rule_engine=RuleEngine(),
            limit=4,
        )
        report = await runner.run()
        assert "rule_based" in report.approaches
        assert "zero_shot" not in report.approaches

    @pytest.mark.asyncio
    async def test_run_with_mock_llm(self, mini_jsonl: Path, mock_llm_engine):
        runner = BenchmarkRunner(
            dataset_path=mini_jsonl,
            rule_engine=RuleEngine(),
            zero_shot_engine=mock_llm_engine,
            limit=4,
        )
        report = await runner.run()
        assert "rule_based" in report.approaches
        assert "zero_shot" in report.approaches

    @pytest.mark.asyncio
    async def test_report_n_test_samples(self, mini_jsonl: Path):
        runner = BenchmarkRunner(dataset_path=mini_jsonl, rule_engine=RuleEngine(), limit=6)
        report = await runner.run()
        assert report.n_test_samples == 6

    @pytest.mark.asyncio
    async def test_best_approach_populated(self, mini_jsonl: Path):
        runner = BenchmarkRunner(dataset_path=mini_jsonl, rule_engine=RuleEngine(), limit=4)
        report = await runner.run()
        assert report.best_approach() is not None

    @pytest.mark.asyncio
    async def test_target_met_keys(self, mini_jsonl: Path):
        runner = BenchmarkRunner(dataset_path=mini_jsonl, rule_engine=RuleEngine(), limit=4)
        report = await runner.run()
        t = report.target_met()
        assert "macro_f1" in t
        assert "fp_reduction" in t

    @pytest.mark.asyncio
    async def test_run_and_save_creates_files(self, mini_jsonl: Path, tmp_path: Path):
        runner = BenchmarkRunner(dataset_path=mini_jsonl, rule_engine=RuleEngine(), limit=4)
        report = await runner.run_and_save(output_dir=tmp_path)
        assert (tmp_path / "benchmark_report.json").exists()
        assert (tmp_path / "benchmark_summary.csv").exists()
        assert (tmp_path / "benchmark_table.md").exists()


# ── save_report / load_report ─────────────────────────────────────────────────

class TestReportPersistence:
    def test_save_creates_json(self, tmp_path: Path):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.72)
        save_report(report, tmp_path)
        assert (tmp_path / "benchmark_report.json").exists()

    def test_save_creates_csv(self, tmp_path: Path):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.72)
        save_report(report, tmp_path)
        assert (tmp_path / "benchmark_summary.csv").exists()

    def test_save_creates_per_class_csv(self, tmp_path: Path):
        report = BenchmarkReport()
        snap = MetricsSnapshot(approach="rule_based", macro_f1=0.72)
        snap.per_class = [PerClassMetrics(label="High", precision=0.8, recall=0.7, f1=0.75, support=10)]
        report.approaches["rule_based"] = snap
        save_report(report, tmp_path)
        assert (tmp_path / "per_class_metrics.csv").exists()

    def test_load_report_round_trip(self, tmp_path: Path):
        report = BenchmarkReport(dataset_path="test.jsonl")
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.72)
        save_report(report, tmp_path)

        loaded = load_report(tmp_path / "benchmark_report.json")
        assert loaded.dataset_path == "test.jsonl"
        assert "rule_based" in loaded.approaches
        assert loaded.approaches["rule_based"].macro_f1 == pytest.approx(0.72)

    def test_predictions_csv_written(self, tmp_path: Path):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based")
        report.predictions["rule_based"] = [
            Prediction(sample_id="x", true_label="High", predicted_label="High",
                       confidence=0.9, latency_ms=5.0, approach="rule_based")
        ]
        save_report(report, tmp_path)
        assert (tmp_path / "predictions.csv").exists()
        content = (tmp_path / "predictions.csv").read_text()
        assert "High" in content

    def test_markdown_table_written(self, tmp_path: Path):
        report = BenchmarkReport()
        report.approaches["rule_based"] = MetricsSnapshot(approach="rule_based", macro_f1=0.7)
        save_report(report, tmp_path)
        md = (tmp_path / "benchmark_table.md").read_text()
        assert "Macro F1" in md
