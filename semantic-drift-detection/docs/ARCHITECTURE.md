# Architecture Overview

## Pipeline

```
Terraform Configurations (.tf files + state)
        ↓
State Acquisition Layer
  - TFConfigParser   → parses .tf files via python-hcl2
  - TFStateParser    → parses terraform.tfstate JSON
  - TFPlanParser     → parses terraform plan -json output
        ↓
Rule-Based Drift Detector  (Approach A — baseline)
  - RuleEngine with 15+ security/compliance rules
  - Output: severity, confidence, rule_matched
        ↓
LLM Reasoning Engine  (Approaches B & C)
  - Mode B: Zero-Shot prompting
  - Mode C: LoRA fine-tuned Mistral/Llama adapter
  - Output: severity, reasoning, impact, confidence
        ↓
Severity Classification
  Critical / High / Medium / Low
        ↓
Remediation Patch Generator
  - Template-based HCL patch construction
  - Safety classification: safe / needs-review / destructive
        ↓
Terraform Validation Sandbox
  - Docker-isolated container
  - terraform validate + terraform plan (no apply)
        ↓
Evaluation Framework
  - Precision, Recall, F1, FPR, Latency
  - Confusion matrices, comparison charts
        ↓
Web Dashboard (Next.js + Tailwind — cyberpunk UI)
  - Live drift feed
  - Analyze, remediate, validate
  - Research metrics visualisation
```

## Component Responsibilities

| Component | File | Responsibility |
|-----------|------|----------------|
| TF Parser | `backend/drift_detection/terraform_parser.py` | Parse .tf, state, plan → DriftEvents |
| Rule Engine | `backend/drift_detection/rule_engine.py` | Approach A baseline detection |
| LLM Engine | `backend/llm/reasoning_engine.py` | Approaches B & C semantic analysis |
| Prompts | `backend/llm/prompts.py` | System, context, task prompt templates |
| Fine-tuner | `backend/llm/finetune.py` | LoRA training pipeline |
| Dataset Gen | `backend/datasets/generator.py` | 1200+ synthetic drift scenarios |
| Patch Gen | `backend/remediation/patch_generator.py` | HCL remediation patches |
| Sandbox | `backend/validation/sandbox.py` | Docker-isolated Terraform validation |
| Evaluator | `backend/evaluation/evaluator.py` | A vs B vs C metrics comparison |
| API | `backend/api/` | FastAPI REST endpoints |
| Dashboard | `frontend/` | Next.js cyberpunk terminal UI |
