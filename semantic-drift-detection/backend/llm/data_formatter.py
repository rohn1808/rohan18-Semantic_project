"""
Dataset formatter for LoRA fine-tuning.

Converts DriftScenario JSONL records into instruction-tuning format
compatible with Mistral-7B-Instruct and Llama-3-8B-Instruct chat templates.

This module is pure Python with no ML dependencies — fully testable on CPU.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from backend.llm.prompts import SYSTEM_PROMPT, sanitise
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ── Chat templates ────────────────────────────────────────────────────────────

def _mistral_format(system: str, user: str, assistant: str) -> str:
    """
    Mistral instruction format.
    System content is prepended to the first user turn.
    """
    return (
        f"<s>[INST] {system}\n\n{user} [/INST] {assistant}</s>"
    )


def _llama3_format(system: str, user: str, assistant: str) -> str:
    """Llama-3 chat format with header tokens."""
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n"
        f"{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
        f"{assistant}<|eot_id|>"
    )


_FORMATTERS = {
    "mistral": _mistral_format,
    "llama3": _llama3_format,
}


# ── Ground-truth response builder ─────────────────────────────────────────────

def build_target_response(scenario: dict) -> str:
    """
    Convert a DriftScenario dict into the expected JSON response
    that the model should learn to produce.
    """
    return json.dumps(
        {
            "severity": scenario["severity"],
            "intentional": scenario.get("intentional", False),
            "reasoning": scenario["explanation"],
            "impact": scenario.get("tags", [])[:3],
            "remediation_summary": _first_line(scenario["remediation_patch"]),
            "confidence": _severity_to_confidence(scenario["severity"]),
        },
        indent=None,
        ensure_ascii=False,
    )


def _first_line(text: str) -> str:
    """Extract the first non-comment, non-empty line from an HCL patch."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            return stripped
    return text.split("\n")[0].strip()


def _severity_to_confidence(severity: str) -> float:
    return {"Critical": 0.95, "High": 0.90, "Medium": 0.82, "Low": 0.75}.get(
        severity, 0.80
    )


# ── User prompt builder ───────────────────────────────────────────────────────

def build_user_prompt(scenario: dict) -> str:
    """Build the user-turn prompt from a DriftScenario dict."""
    lines = [
        "Analyse this Terraform drift:",
        f"Resource: {sanitise(scenario['resource_type'])}.{sanitise(scenario['resource_name'])}",
        f"Field: {sanitise(scenario['field_changed'])}",
        f"Before (declared): {sanitise(scenario['before_value'])}",
        f"After (live state): {sanitise(scenario['after_value'])}",
        f"Provider: {sanitise(scenario['provider'].upper())} | Environment: {sanitise(scenario.get('environment', 'prod'))}",
    ]
    if scenario.get("original_config"):
        lines += [
            "\nDeclared Terraform config:",
            f"```hcl\n{sanitise(scenario['original_config'])}\n```",
        ]
    if scenario.get("drifted_config"):
        lines += [
            "\nLive (drifted) config:",
            f"```hcl\n{sanitise(scenario['drifted_config'])}\n```",
        ]
    lines.append("\nProvide your security analysis as valid JSON only.")
    return "\n".join(lines)


# ── Main formatter ────────────────────────────────────────────────────────────

class DataFormatter:
    """
    Converts JSONL drift scenarios into instruction-tuning training samples.

    Each record in the output contains:
      - 'text'     : full formatted string for SFTTrainer
      - 'id'       : scenario id for traceability
      - 'severity' : ground-truth label for eval metric computation
    """

    def __init__(self, chat_template: str = "mistral") -> None:
        if chat_template not in _FORMATTERS:
            raise ValueError(
                f"Unknown chat_template '{chat_template}'. "
                f"Choose from: {list(_FORMATTERS)}"
            )
        self._fmt = _FORMATTERS[chat_template]
        self.chat_template = chat_template

    def format_scenario(self, scenario: dict) -> dict:
        """Format a single scenario dict into a training record."""
        user = build_user_prompt(scenario)
        assistant = build_target_response(scenario)
        text = self._fmt(SYSTEM_PROMPT, user, assistant)
        return {
            "text": text,
            "id": scenario.get("id", ""),
            "severity": scenario.get("severity", ""),
        }

    def format_file(self, path: str | Path) -> list[dict]:
        """Load a JSONL file and format every record."""
        path = Path(path)
        records = []
        skipped = 0
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                scenario = json.loads(line)
                records.append(self.format_scenario(scenario))
            except (json.JSONDecodeError, KeyError) as exc:
                skipped += 1
                logger.warning("format_skipped", error=str(exc))
        logger.info(
            "file_formatted",
            path=str(path),
            records=len(records),
            skipped=skipped,
        )
        return records

    def iter_file(self, path: str | Path) -> Iterator[dict]:
        """Memory-efficient streaming iterator over a JSONL file."""
        path = Path(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                scenario = json.loads(line)
                yield self.format_scenario(scenario)
            except (json.JSONDecodeError, KeyError):
                continue

    def estimate_tokens(self, record: dict) -> int:
        """Rough token estimate for the formatted text."""
        return len(record["text"]) // 4
