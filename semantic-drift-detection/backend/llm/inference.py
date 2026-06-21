"""
LoRA Inference Wrapper — loads base model + adapter for Approach C.

Provides a drop-in backend for LLMReasoningEngine(mode="fine_tuned").
The adapter is loaded lazily on first call so startup is fast.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.utils.logger import get_logger

logger = get_logger(__name__)


class LoRAInference:
    """
    Async-compatible inference backend that loads a base LLM + LoRA adapter.

    Designed to be passed as _backend to LLMReasoningEngine:
        engine = LLMReasoningEngine(
            mode="fine_tuned",
            _backend=LoRAInference(base_model, adapter_path)
        )
    """

    def __init__(
        self,
        base_model_name: str = "mistralai/Mistral-7B-Instruct-v0.2",
        adapter_path: str = "./models/lora_adapter",
        max_new_tokens: int = 512,
        temperature: float = 0.1,
        chat_template: str = "mistral",
    ) -> None:
        self.base_model_name = base_model_name
        self.adapter_path = Path(adapter_path)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.chat_template = chat_template
        self._pipeline: Any = None

    def is_adapter_available(self) -> bool:
        """True if the LoRA adapter checkpoint exists on disk."""
        return (self.adapter_path / "adapter_config.json").exists()

    def _load(self) -> None:
        if self._pipeline is not None:
            return

        if not self.is_adapter_available():
            raise FileNotFoundError(
                f"LoRA adapter not found at {self.adapter_path}. "
                "Run 'make train' to fine-tune the model first."
            )

        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        logger.info(
            "loading_lora_model",
            base=self.base_model_name,
            adapter=str(self.adapter_path),
        )

        tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_path))
        tokenizer.pad_token = tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        model = PeftModel.from_pretrained(base_model, str(self.adapter_path))
        model = model.merge_and_unload()  # merge adapter weights for faster inference

        self._pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            do_sample=self.temperature > 0,
            return_full_text=False,
        )
        logger.info("lora_model_loaded")

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Generate a response for the given chat messages."""
        self._load()

        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(self.adapter_path))
        if hasattr(tokenizer, "apply_chat_template"):
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            prompt = _fallback_format(messages, self.chat_template)

        outputs = self._pipeline(prompt)
        return outputs[0]["generated_text"].strip()

    def unload(self) -> None:
        """Release model from memory."""
        self._pipeline = None
        logger.info("lora_model_unloaded")


def _fallback_format(messages: list[dict[str, str]], template: str) -> str:
    """Manual chat formatting when tokenizer has no apply_chat_template."""
    if template == "mistral":
        parts = []
        system_content = ""
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            elif msg["role"] == "user":
                prefix = f"{system_content}\n\n" if system_content else ""
                parts.append(f"<s>[INST] {prefix}{msg['content']} [/INST]")
                system_content = ""
            elif msg["role"] == "assistant":
                parts.append(f"{msg['content']}</s>")
        return "".join(parts)

    if template == "llama3":
        parts = ["<|begin_of_text|>"]
        for msg in messages:
            parts.append(
                f"<|start_header_id|>{msg['role']}<|end_header_id|>\n"
                f"{msg['content']}<|eot_id|>"
            )
        parts.append("<|start_header_id|>assistant<|end_header_id|>\n")
        return "".join(parts)

    # Generic fallback
    return "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
