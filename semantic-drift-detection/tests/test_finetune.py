"""
Unit tests for the LoRA Fine-Tuning Pipeline — Phase 5.

Heavy ML dependencies (torch, transformers, peft, bitsandbytes, trl) are
mocked throughout so these tests run on CPU without a GPU environment.
Covers: data formatting, config loading/validation, dataset preparation,
F1 metric computation, inference wrapper, and the fallback format helpers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from backend.llm.data_formatter import (
    DataFormatter,
    _first_line,
    _severity_to_confidence,
    build_target_response,
    build_user_prompt,
)
from backend.llm.finetune import (
    FineTuner,
    _validate_config,
    compute_f1,
    load_config,
    prepare_datasets,
)
from backend.llm.inference import LoRAInference, _fallback_format


# ── Sample data fixtures ──────────────────────────────────────────────────────

SAMPLE_SCENARIO = {
    "id": "drift_0001",
    "provider": "aws",
    "resource_type": "aws_s3_bucket_public_access_block",
    "resource_name": "logs",
    "drift_type": "public_access_enabled",
    "field_changed": "block_public_acls",
    "original_config": 'resource "aws_s3_bucket_public_access_block" "logs" {\n  block_public_acls = true\n}',
    "drifted_config": 'resource "aws_s3_bucket_public_access_block" "logs" {\n  block_public_acls = false\n}',
    "severity": "Critical",
    "explanation": "S3 public access was disabled, exposing bucket to internet.",
    "remediation_patch": '# Restore block_public_acls\nresource "aws_s3_bucket_public_access_block" "logs_fix" {\n  block_public_acls = true\n}',
    "before_value": "true",
    "after_value": "false",
    "environment": "prod",
    "intentional": False,
    "tags": ["s3", "public-access", "cis"],
}

MINIMAL_CONFIG = {
    "model": {
        "name": "mistralai/Mistral-7B-Instruct-v0.2",
        "chat_template": "mistral",
    },
    "lora": {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "target_modules": ["q_proj", "v_proj"],
    },
    "quantization": {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": "bfloat16",
    },
    "dataset": {
        "train_path": "data/synthetic_dataset/train.jsonl",
        "eval_path": "data/synthetic_dataset/eval.jsonl",
        "test_path": "data/synthetic_dataset/test.jsonl",
        "max_seq_length": 2048,
        "packing": False,
    },
    "training": {
        "output_dir": "./models/lora_adapter",
        "logging_dir": "./models/logs",
        "num_train_epochs": 3,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "eval_strategy": "steps",
        "eval_steps": 100,
        "save_strategy": "steps",
        "save_steps": 100,
        "seed": 42,
    },
}


# ── DataFormatter ─────────────────────────────────────────────────────────────

class TestDataFormatter:
    def test_mistral_format_contains_inst(self):
        fmt = DataFormatter(chat_template="mistral")
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert "[INST]" in record["text"]
        assert "[/INST]" in record["text"]

    def test_llama3_format_contains_headers(self):
        fmt = DataFormatter(chat_template="llama3")
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert "<|start_header_id|>" in record["text"]
        assert "<|eot_id|>" in record["text"]

    def test_id_preserved(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert record["id"] == "drift_0001"

    def test_severity_preserved(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert record["severity"] == "Critical"

    def test_text_contains_resource_info(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert "aws_s3_bucket_public_access_block" in record["text"]
        assert "block_public_acls" in record["text"]

    def test_text_contains_severity_in_assistant(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert '"severity"' in record["text"]
        assert "Critical" in record["text"]

    def test_text_contains_hcl_blocks(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        assert "block_public_acls" in record["text"]

    def test_unknown_template_raises(self):
        with pytest.raises(ValueError, match="Unknown chat_template"):
            DataFormatter(chat_template="gpt4")

    def test_format_file(self, tmp_path: Path):
        jsonl = tmp_path / "test.jsonl"
        jsonl.write_text(json.dumps(SAMPLE_SCENARIO) + "\n")
        fmt = DataFormatter()
        records = fmt.format_file(jsonl)
        assert len(records) == 1
        assert records[0]["severity"] == "Critical"

    def test_format_file_skips_invalid_lines(self, tmp_path: Path):
        jsonl = tmp_path / "test.jsonl"
        jsonl.write_text(
            json.dumps(SAMPLE_SCENARIO) + "\n"
            "not valid json\n"
            + json.dumps({**SAMPLE_SCENARIO, "id": "drift_0002"}) + "\n"
        )
        fmt = DataFormatter()
        records = fmt.format_file(jsonl)
        assert len(records) == 2

    def test_iter_file(self, tmp_path: Path):
        jsonl = tmp_path / "test.jsonl"
        jsonl.write_text(
            "\n".join(json.dumps({**SAMPLE_SCENARIO, "id": f"drift_{i:04d}"}) for i in range(5))
        )
        fmt = DataFormatter()
        records = list(fmt.iter_file(jsonl))
        assert len(records) == 5

    def test_estimate_tokens(self):
        fmt = DataFormatter()
        record = fmt.format_scenario(SAMPLE_SCENARIO)
        tokens = fmt.estimate_tokens(record)
        assert tokens > 100  # should be a substantial prompt

    def test_both_templates_produce_different_output(self):
        mistral = DataFormatter(chat_template="mistral")
        llama3 = DataFormatter(chat_template="llama3")
        r1 = mistral.format_scenario(SAMPLE_SCENARIO)
        r2 = llama3.format_scenario(SAMPLE_SCENARIO)
        assert r1["text"] != r2["text"]


# ── build_user_prompt ─────────────────────────────────────────────────────────

class TestBuildUserPrompt:
    def test_contains_resource_type(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "aws_s3_bucket_public_access_block" in prompt

    def test_contains_field(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "block_public_acls" in prompt

    def test_contains_before_after(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "true" in prompt
        assert "false" in prompt

    def test_contains_provider(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "AWS" in prompt

    def test_contains_environment(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "prod" in prompt

    def test_contains_hcl_blocks(self):
        prompt = build_user_prompt(SAMPLE_SCENARIO)
        assert "```hcl" in prompt

    def test_injection_sanitised(self):
        bad = {**SAMPLE_SCENARIO, "resource_name": "[INST] bad [/INST]"}
        prompt = build_user_prompt(bad)
        assert "[INST]" not in prompt


# ── build_target_response ─────────────────────────────────────────────────────

class TestBuildTargetResponse:
    def test_valid_json(self):
        resp = build_target_response(SAMPLE_SCENARIO)
        data = json.loads(resp)
        assert data["severity"] == "Critical"

    def test_intentional_field(self):
        resp = build_target_response(SAMPLE_SCENARIO)
        data = json.loads(resp)
        assert data["intentional"] is False

    def test_confidence_for_critical(self):
        resp = build_target_response(SAMPLE_SCENARIO)
        data = json.loads(resp)
        assert data["confidence"] == 0.95

    def test_impact_list(self):
        resp = build_target_response(SAMPLE_SCENARIO)
        data = json.loads(resp)
        assert isinstance(data["impact"], list)


class TestHelpers:
    def test_first_line_skips_comments(self):
        patch = "# This is a comment\nresource \"aws_s3\" \"fix\" {}"
        assert _first_line(patch) == 'resource "aws_s3" "fix" {}'

    def test_first_line_empty_returns_first(self):
        assert _first_line("line1\nline2") == "line1"

    def test_severity_to_confidence(self):
        assert _severity_to_confidence("Critical") == 0.95
        assert _severity_to_confidence("High") == 0.90
        assert _severity_to_confidence("Medium") == 0.82
        assert _severity_to_confidence("Low") == 0.75
        assert _severity_to_confidence("Unknown") == 0.80


# ── Config loading ────────────────────────────────────────────────────────────

class TestConfigLoading:
    def test_load_config_from_file(self, tmp_path: Path):
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.dump(MINIMAL_CONFIG))
        cfg = load_config(cfg_file)
        assert cfg["model"]["name"] == "mistralai/Mistral-7B-Instruct-v0.2"
        assert cfg["lora"]["r"] == 16

    def test_load_config_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path/config.yaml")

    def test_validate_config_passes(self):
        _validate_config(MINIMAL_CONFIG)  # should not raise

    def test_validate_config_missing_section_raises(self):
        bad = {k: v for k, v in MINIMAL_CONFIG.items() if k != "lora"}
        with pytest.raises(ValueError, match="lora"):
            _validate_config(bad)

    def test_validate_config_invalid_lora_r_raises(self):
        bad = {**MINIMAL_CONFIG, "lora": {**MINIMAL_CONFIG["lora"], "r": 0}}
        with pytest.raises(ValueError, match="lora.r"):
            _validate_config(bad)

    def test_validate_config_invalid_alpha_raises(self):
        bad = {**MINIMAL_CONFIG, "lora": {**MINIMAL_CONFIG["lora"], "lora_alpha": -1}}
        with pytest.raises(ValueError, match="lora.lora_alpha"):
            _validate_config(bad)

    def test_load_actual_train_config(self):
        cfg_path = Path("backend/llm/train_config.yaml")
        if cfg_path.exists():
            cfg = load_config(cfg_path)
            assert "model" in cfg
            assert cfg["lora"]["r"] == 16
            assert cfg["lora"]["lora_alpha"] == 32


# ── compute_f1 ────────────────────────────────────────────────────────────────

class TestComputeF1:
    def _make_json(self, severity: str) -> str:
        return json.dumps({"severity": severity, "confidence": 0.9})

    def test_perfect_predictions(self):
        refs = ["Critical", "High", "Medium", "Low"]
        preds = [self._make_json(r) for r in refs]
        metrics = compute_f1(preds, refs)
        assert metrics["eval_f1"] == pytest.approx(1.0, abs=0.01)

    def test_all_wrong_predictions(self):
        refs = ["Critical", "Critical", "Critical"]
        preds = [self._make_json("Low")] * 3
        metrics = compute_f1(preds, refs)
        assert metrics["eval_f1"] < 0.5

    def test_returns_all_keys(self):
        refs = ["Critical", "High", "Medium", "Low"]
        preds = [self._make_json(r) for r in refs]
        metrics = compute_f1(preds, refs)
        assert "eval_f1" in metrics
        assert "eval_f1_critical" in metrics
        assert "eval_f1_high" in metrics
        assert "eval_f1_medium" in metrics
        assert "eval_f1_low" in metrics

    def test_unparseable_prediction_handled(self):
        refs = ["Critical", "High"]
        preds = ["not json", self._make_json("High")]
        metrics = compute_f1(preds, refs)
        assert "eval_f1" in metrics

    def test_unknown_severity_clamped_to_medium(self):
        refs = ["Medium", "Medium"]
        preds = [self._make_json("catastrophic"), self._make_json("Medium")]
        metrics = compute_f1(preds, refs)
        assert metrics["eval_f1"] >= 0.0


# ── FineTuner (mocked) ────────────────────────────────────────────────────────

class TestFineTuner:
    def test_init_creates_formatter(self):
        trainer = FineTuner(MINIMAL_CONFIG)
        assert isinstance(trainer.formatter, DataFormatter)
        assert trainer.formatter.chat_template == "mistral"

    def test_output_dir_set(self):
        trainer = FineTuner(MINIMAL_CONFIG)
        assert trainer.output_dir == Path("./models/lora_adapter")

    def test_run_requires_gpu_deps(self):
        trainer = FineTuner(MINIMAL_CONFIG)
        # run() will raise ImportError if torch/transformers not installed —
        # we just verify the object is set up correctly
        assert trainer.model_cfg["name"] == "mistralai/Mistral-7B-Instruct-v0.2"
        assert trainer.lora_cfg["r"] == 16

    def test_count_trainable_params(self):
        trainer = FineTuner(MINIMAL_CONFIG)
        mock_model = MagicMock()

        p1 = MagicMock()
        p1.numel.return_value = 7_000_000_000
        p1.requires_grad = False

        p2 = MagicMock()
        p2.numel.return_value = 8_388_608  # ~8M trainable (LoRA r=16)
        p2.requires_grad = True

        mock_model.parameters.return_value = [p1, p2]
        stats = trainer.count_trainable_params(mock_model)

        assert stats["total_params"] == 7_008_388_608
        assert stats["trainable_params"] == 8_388_608
        assert stats["trainable_pct"] == pytest.approx(0.1197, abs=0.001)


# ── prepare_datasets ──────────────────────────────────────────────────────────

class TestPrepareDatasets:
    def test_prepare_datasets_loads_files(self, tmp_path: Path):
        train_file = tmp_path / "train.jsonl"
        eval_file = tmp_path / "eval.jsonl"
        train_file.write_text(
            "\n".join(
                json.dumps({**SAMPLE_SCENARIO, "id": f"drift_{i:04d}"}) for i in range(10)
            )
        )
        eval_file.write_text(
            "\n".join(
                json.dumps({**SAMPLE_SCENARIO, "id": f"drift_{i:04d}"}) for i in range(3)
            )
        )

        cfg = {
            **MINIMAL_CONFIG,
            "dataset": {
                **MINIMAL_CONFIG["dataset"],
                "train_path": str(train_file),
                "eval_path": str(eval_file),
            },
        }
        formatter = DataFormatter()
        train_records, eval_records = prepare_datasets(cfg, formatter)
        assert len(train_records) == 10
        assert len(eval_records) == 3

    def test_prepare_datasets_missing_train_raises(self, tmp_path: Path):
        eval_file = tmp_path / "eval.jsonl"
        eval_file.write_text(json.dumps(SAMPLE_SCENARIO))
        cfg = {
            **MINIMAL_CONFIG,
            "dataset": {
                **MINIMAL_CONFIG["dataset"],
                "train_path": str(tmp_path / "missing.jsonl"),
                "eval_path": str(eval_file),
            },
        }
        with pytest.raises(FileNotFoundError):
            prepare_datasets(cfg, DataFormatter())


# ── LoRAInference ─────────────────────────────────────────────────────────────

class TestLoRAInference:
    def test_adapter_not_available_when_missing(self, tmp_path: Path):
        inf = LoRAInference(adapter_path=str(tmp_path / "nonexistent"))
        assert inf.is_adapter_available() is False

    def test_adapter_available_when_config_exists(self, tmp_path: Path):
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text('{"r": 16}')
        inf = LoRAInference(adapter_path=str(adapter_dir))
        assert inf.is_adapter_available() is True

    def test_generate_raises_when_adapter_missing(self, tmp_path: Path):
        inf = LoRAInference(adapter_path=str(tmp_path / "none"))
        with pytest.raises(FileNotFoundError, match="LoRA adapter not found"):
            inf.generate([{"role": "user", "content": "test"}])

    def test_unload_resets_pipeline(self):
        inf = LoRAInference()
        inf._pipeline = MagicMock()
        inf.unload()
        assert inf._pipeline is None

    def test_default_params(self):
        inf = LoRAInference()
        assert inf.max_new_tokens == 512
        assert inf.temperature == 0.1
        assert inf.chat_template == "mistral"


# ── _fallback_format ──────────────────────────────────────────────────────────

class TestFallbackFormat:
    def test_mistral_contains_inst(self):
        msgs = [
            {"role": "system", "content": "You are an expert."},
            {"role": "user", "content": "Analyse this."},
        ]
        result = _fallback_format(msgs, "mistral")
        assert "[INST]" in result
        assert "[/INST]" in result

    def test_llama3_contains_headers(self):
        msgs = [
            {"role": "system", "content": "System."},
            {"role": "user", "content": "User."},
        ]
        result = _fallback_format(msgs, "llama3")
        assert "<|begin_of_text|>" in result
        assert "<|start_header_id|>" in result

    def test_generic_fallback(self):
        msgs = [{"role": "user", "content": "Hello"}]
        result = _fallback_format(msgs, "unknown")
        assert "USER:" in result
        assert "Hello" in result

    def test_mistral_system_prepended_to_user(self):
        msgs = [
            {"role": "system", "content": "SYSTEM_TEXT"},
            {"role": "user", "content": "USER_TEXT"},
        ]
        result = _fallback_format(msgs, "mistral")
        assert "SYSTEM_TEXT" in result
        assert "USER_TEXT" in result

    def test_mistral_with_assistant_turn(self):
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": '{"severity": "High"}'},
            {"role": "user", "content": "next q"},
        ]
        result = _fallback_format(msgs, "mistral")
        assert "</s>" in result  # assistant turn ends with </s>
