"""
LoRA Fine-Tuning Pipeline — Approach C.

Implements QLoRA (4-bit NF4) fine-tuning of Mistral-7B-Instruct or
Llama-3-8B-Instruct using PEFT LoRA adapters on the synthetic drift dataset.

The fine-tuned adapter is saved to models/lora_adapter/ and loaded at
inference time by the LLMReasoningEngine (mode="fine_tuned").

Usage
-----
python -m backend.llm.finetune --config backend/llm/train_config.yaml
# or via Makefile:
make train
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import yaml

from backend.llm.data_formatter import DataFormatter
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── Config loader ─────────────────────────────────────────────────────────────

def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate the YAML training config."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: dict) -> None:
    required_sections = ["model", "lora", "dataset", "training"]
    for section in required_sections:
        if section not in cfg:
            raise ValueError(f"Missing required config section: '{section}'")
    lora = cfg["lora"]
    if lora.get("r", 0) <= 0:
        raise ValueError("lora.r must be a positive integer")
    if lora.get("lora_alpha", 0) <= 0:
        raise ValueError("lora.lora_alpha must be positive")


# ── Dataset preparation ───────────────────────────────────────────────────────

def prepare_datasets(cfg: dict, formatter: DataFormatter) -> tuple[list[dict], list[dict]]:
    """Load and format train + eval JSONL files into training records."""
    train_path = Path(cfg["dataset"]["train_path"])
    eval_path = Path(cfg["dataset"]["eval_path"])

    if not train_path.exists():
        raise FileNotFoundError(f"Train dataset not found: {train_path}")
    if not eval_path.exists():
        raise FileNotFoundError(f"Eval dataset not found: {eval_path}")

    logger.info("loading_train_dataset", path=str(train_path))
    train_records = formatter.format_file(train_path)

    logger.info("loading_eval_dataset", path=str(eval_path))
    eval_records = formatter.format_file(eval_path)

    logger.info(
        "datasets_ready",
        train_size=len(train_records),
        eval_size=len(eval_records),
    )
    return train_records, eval_records


# ── F1 metric for eval ────────────────────────────────────────────────────────

def _extract_severity_from_prediction(text: str) -> str:
    """Parse severity label out of a model-generated JSON string."""
    try:
        data = json.loads(text.strip())
        return data.get("severity", "Medium")
    except json.JSONDecodeError:
        import re
        m = re.search(r'"severity"\s*:\s*"(\w+)"', text)
        return m.group(1) if m else "Medium"


def compute_f1(predictions: list[str], references: list[str]) -> dict[str, float]:
    """
    Compute macro-averaged F1 across severity classes.
    Used as the primary evaluation metric during fine-tuning.
    """
    from sklearn.metrics import classification_report, f1_score

    labels = ["Critical", "High", "Medium", "Low"]
    pred_labels = [_extract_severity_from_prediction(p) for p in predictions]

    # Clamp unknown predictions to "Medium"
    valid = set(labels)
    pred_labels = [p if p in valid else "Medium" for p in pred_labels]
    ref_labels = [r if r in valid else "Medium" for r in references]

    macro_f1 = f1_score(ref_labels, pred_labels, labels=labels, average="macro", zero_division=0)
    report = classification_report(
        ref_labels, pred_labels, labels=labels, output_dict=True, zero_division=0
    )

    return {
        "eval_f1": macro_f1,
        "eval_f1_critical": report.get("Critical", {}).get("f1-score", 0.0),
        "eval_f1_high": report.get("High", {}).get("f1-score", 0.0),
        "eval_f1_medium": report.get("Medium", {}).get("f1-score", 0.0),
        "eval_f1_low": report.get("Low", {}).get("f1-score", 0.0),
    }


# ── FineTuner ─────────────────────────────────────────────────────────────────

class FineTuner:
    """
    Orchestrates QLoRA fine-tuning of the base LLM.

    All heavy imports (torch, transformers, peft, bitsandbytes, trl) are
    deferred to run() so this class can be instantiated and tested on CPU
    without a GPU environment.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.cfg = config
        self.model_cfg = config["model"]
        self.lora_cfg = config["lora"]
        self.quant_cfg = config.get("quantization", {})
        self.train_cfg = config["training"]
        self.dataset_cfg = config["dataset"]
        self.output_dir = Path(self.train_cfg["output_dir"])
        self.formatter = DataFormatter(
            chat_template=self.model_cfg.get("chat_template", "mistral")
        )

    # ── Public entry point ────────────────────────────────────────────────────

    def run(self) -> None:
        """Full training loop: load model → apply LoRA → train → save."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            TrainingArguments,
        )
        from trl import SFTTrainer

        t_start = time.monotonic()
        logger.info("finetune_start", model=self.model_cfg["name"])

        # 1. Quantisation config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.quant_cfg.get("load_in_4bit", True),
            bnb_4bit_quant_type=self.quant_cfg.get("bnb_4bit_quant_type", "nf4"),
            bnb_4bit_compute_dtype=getattr(
                torch, self.quant_cfg.get("bnb_4bit_compute_dtype", "bfloat16")
            ),
            bnb_4bit_use_double_quant=self.quant_cfg.get("bnb_4bit_use_double_quant", True),
        )

        # 2. Load base model
        logger.info("loading_base_model", name=self.model_cfg["name"])
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_cfg["name"],
            trust_remote_code=self.model_cfg.get("trust_remote_code", False),
        )
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"

        model = AutoModelForCausalLM.from_pretrained(
            self.model_cfg["name"],
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=self.model_cfg.get("trust_remote_code", False),
        )
        model = prepare_model_for_kbit_training(model)

        # 3. Apply LoRA
        lora_config = LoraConfig(
            r=self.lora_cfg["r"],
            lora_alpha=self.lora_cfg["lora_alpha"],
            lora_dropout=self.lora_cfg.get("lora_dropout", 0.05),
            bias=self.lora_cfg.get("bias", "none"),
            task_type=TaskType.CAUSAL_LM,
            target_modules=self.lora_cfg.get("target_modules", ["q_proj", "v_proj"]),
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

        # 4. Load datasets
        train_records, eval_records = prepare_datasets(self.cfg, self.formatter)
        train_dataset = Dataset.from_list(train_records)
        eval_dataset = Dataset.from_list(eval_records)

        # 5. Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            logging_dir=self.train_cfg.get("logging_dir", "./models/logs"),
            num_train_epochs=self.train_cfg.get("num_train_epochs", 3),
            per_device_train_batch_size=self.train_cfg.get("per_device_train_batch_size", 4),
            per_device_eval_batch_size=self.train_cfg.get("per_device_eval_batch_size", 4),
            gradient_accumulation_steps=self.train_cfg.get("gradient_accumulation_steps", 4),
            gradient_checkpointing=self.train_cfg.get("gradient_checkpointing", True),
            learning_rate=float(self.train_cfg.get("learning_rate", 2e-4)),
            weight_decay=self.train_cfg.get("weight_decay", 0.001),
            lr_scheduler_type=self.train_cfg.get("lr_scheduler_type", "cosine"),
            warmup_ratio=self.train_cfg.get("warmup_ratio", 0.05),
            optim=self.train_cfg.get("optim", "paged_adamw_32bit"),
            fp16=self.train_cfg.get("fp16", False),
            bf16=self.train_cfg.get("bf16", True),
            max_grad_norm=self.train_cfg.get("max_grad_norm", 0.3),
            evaluation_strategy=self.train_cfg.get("eval_strategy", "steps"),
            eval_steps=self.train_cfg.get("eval_steps", 100),
            save_strategy=self.train_cfg.get("save_strategy", "steps"),
            save_steps=self.train_cfg.get("save_steps", 100),
            save_total_limit=self.train_cfg.get("save_total_limit", 3),
            load_best_model_at_end=self.train_cfg.get("load_best_model_at_end", True),
            metric_for_best_model=self.train_cfg.get("metric_for_best_model", "eval_f1"),
            greater_is_better=True,
            report_to=self.train_cfg.get("report_to", "none"),
            seed=self.train_cfg.get("seed", 42),
            dataloader_num_workers=self.train_cfg.get("dataloader_num_workers", 0),
        )

        # 6. SFT Trainer
        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            dataset_text_field="text",
            max_seq_length=self.dataset_cfg.get("max_seq_length", 2048),
            packing=self.dataset_cfg.get("packing", False),
        )

        # 7. Train
        logger.info("training_start")
        trainer.train()

        # 8. Save adapter
        self.output_dir.mkdir(parents=True, exist_ok=True)
        trainer.model.save_pretrained(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))

        elapsed = time.monotonic() - t_start
        logger.info(
            "finetune_complete",
            output_dir=str(self.output_dir),
            elapsed_seconds=round(elapsed, 1),
        )
        print(f"\nTraining complete. Adapter saved to: {self.output_dir}")

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count_trainable_params(self, model: Any) -> dict[str, int]:
        """Count total vs trainable parameters (for reporting)."""
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": round(trainable / total * 100, 4) if total > 0 else 0.0,
        }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="LoRA fine-tune a base LLM for Terraform drift detection"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="backend/llm/train_config.yaml",
        help="Path to training config YAML",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    trainer = FineTuner(cfg)
    trainer.run()


if __name__ == "__main__":
    main()
