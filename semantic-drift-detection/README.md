# Semantic Drift Detection in Infrastructure-as-Code using Large Language Models

**MSc Artificial Intelligence Dissertation**
**Heriot-Watt University | 2025–2026**
**Author: Rohan Gupta**

---

## What this is

A working, locally-runnable framework that detects **semantic configuration drift** in
Terraform IaC and assesses it with a **fine-tuned LLM**. Deployed cloud resources diverge
from their declared configuration (console edits, scaling events, misconfigurations);
traditional drift tools compare structure only — they cannot judge *how dangerous* a
change is. This system adds that judgement:

- **Severity classification** (Critical / High / Medium / Low) **+ a 0–10 risk score**
- **Grounded reasoning** — the model cites the governing security policy and CWE
- **Remediation patch generation**, checked by **real `terraform validate`**
- Runs **entirely locally**: the fine-tuned 3B model is served by Ollama (~2 GB, CPU/Metal)

The model is **Qwen2.5-Coder-3B-Instruct**, LoRA fine-tuned on a purpose-built, grounded
drift dataset and quantised to Q4_K_M GGUF.

---

## Research design & measured results

Three approaches are compared on the **same held-out test set** — 156 drift cases whose
governing policies were **never seen in training** (leakage-free, policy-disjoint split):

| Approach | Method | Macro-F1 | Accuracy | Risk MAE (0–10) |
|---|---|:--:|:--:|:--:|
| A | Rule-based baseline (19 rules) | 0.178 | 0.391 | — |
| B | Zero-shot LLM (base Qwen2.5-Coder-3B) | 0.308 | 0.487 | 2.10 |
| **C** | **Fine-tuned LLM (this work)** | **0.347** | **0.500** | **1.89** |

Key findings:

- **Rules don't generalise:** the rule baseline *fired on only 7.1%* of unseen-policy
  cases (per-class F1: Critical 0.00, Medium 0.00) — fixed rule vocabularies cannot cover
  the policy space.
- **LLM reasoning beats rules** (B vs A: +73% macro-F1) and **fine-tuning beats
  zero-shot** (C vs B: +13% macro-F1, −10% risk error). The zero-shot model over-predicts
  "Medium"; fine-tuning teaches genuine severity discrimination (High F1 0.15 → 0.50).
- **Quantisation is free:** the local Q4 model reproduces the full-precision training
  result (0.347 vs 0.344 macro-F1).

Figures, per-class breakdowns, worked examples, and the full-pipeline demo transcript are
in `backend/evaluation/results/`.

### Honest limitations

- Absolute accuracy is modest (~50%); the contribution is the **grounded methodology,
  leakage-free evaluation, and measured improvement over baselines**, not a SOTA score.
- **Critical** severity is under-represented (n=2 in test) and effectively unmeasurable.
- The model **under-calls severity out-of-distribution**: on hand-written configs whose
  formatting differs from the training corpus it tends to answer "compliant/Low".
  A style-diversified, Critical-upweighted training set targeting exactly this is built
  and committed (`grounded_dataset_v2/`, 8,559 examples) but not yet trained.
- Reasoning text from the 3B model can be repetitive; severity/risk/policy fields are the
  reliable outputs.

---

## How the labels stay honest (grounding)

Severity labels are **not** hand-authored. A grounding knowledge base is built from three
independent, industry-standard IaC scanners:

| Source | Contribution |
|---|---|
| **KICS** (Checkmarx) | 340 AWS Terraform policies: severity, 0–10 risk score, CWE, and labelled violating/compliant `.tf` fixtures — the label authority |
| **Checkov** (Prisma) | 366 policy definitions: resource coverage + rationale |
| **tfsec / Trivy** (Aqua) | 175 checks: severity cross-reference + remediation text |

Dataset construction (`backend/datasets/`):
- **Policy-anchored examples** from KICS fixture pairs + **2,327 real-world violations**
  mined by scanning a 252-repository AWS Terraform corpus (26k `.tf` files; index in
  `aws_terraform_repositories.xlsx`, corpus itself not committed — reproducible via the
  spreadsheet's clone URLs).
- **Both drift directions** are taught: introducing a violation inherits the policy's
  severity; remediating or cosmetic changes are labelled safe.
- **Leakage-free splits by policy family** — verified zero shared policies *and* zero
  shared config text between train and eval/test.

---

## Architecture (as built)

```
Terraform configs / state / plan
        │
        ├── TF Parser                 backend/drift_detection/terraform_parser.py
        │
        ├── A · Rule Engine           backend/drift_detection/rule_engine.py   (baseline)
        │
        ├── B/C · GroundedAnalyzer    backend/llm/grounded_analyzer.py
        │        └── Ollama ▸ semantic-drift (fine-tuned Qwen2.5-Coder-3B, Q4 GGUF)
        │            → severity · risk 0–10 · reasoning · policy id · CWE
        │
        ├── Patch Generator           backend/remediation/patch_generator.py
        │
        ├── Terraform Sandbox         backend/validation/sandbox.py  (real `terraform validate`)
        │
        ├── Evaluation Framework      backend/evaluation/  (A/B/C benchmark, plots, examples)
        │
        └── FastAPI                   backend/api/  →  /docs · /health · /api/v1/*
```

---

## Quickstart (run it locally)

Prerequisites: Python 3.11+, [Ollama](https://ollama.com). Optional: Terraform CLI
(`brew install hashicorp/tap/terraform`) for the validation stage; KICS
(`brew install kics`) to rebuild datasets from scratch.

```bash
# 1 · Install runtime dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2 · Get the fine-tuned model into Ollama
#     Train it yourself (free Colab T4, ~1 h): docs/FINETUNING.md
#     then place the exported GGUF at deploy/ollama/semantic-drift-q4.gguf
cd deploy/ollama && ollama create semantic-drift -f Modelfile && cd ../..

# 3 · Start the API (uses the Ollama model by default: llm_backend=ollama)
uvicorn backend.api.main:app --port 8000
#     → http://localhost:8000/docs   (Swagger)   ·   /health

# 4 · End-to-end demo: detect → analyse → remediate → terraform validate
python demo_pipeline.py                      # built-in example
python demo_pipeline.py --test-id gd_00416   # real unseen-policy test case
```

### Reproduce the evaluation

```bash
python -m backend.evaluation.ollama_eval --model semantic-drift \
    --dataset grounded_dataset_augmented/test.chat.jsonl          # Approach C
python -m backend.evaluation.ollama_eval --model qwen2.5-coder:3b \
    --approach zero_shot --dataset grounded_dataset_augmented/test.chat.jsonl   # B
python -m backend.evaluation.approach_a                           # A + merge table
python -m backend.evaluation.plots                                # figures
python -m backend.evaluation.report_examples --model semantic-drift \
    --dataset grounded_dataset_augmented/test.jsonl --n 10        # worked examples
```

### Rebuild the datasets (optional)

```bash
# clone the three scanner repos into ../datasource/policy_sources (kics/checkov/trivy-checks)
python -m backend.grounding.build_kb                 # label-authority KB
python -m backend.datasets.grounded_builder          # fixture-based dataset
kics scan -p ../datasource --exclude-paths ../datasource/policy_sources \
     -t Terraform --report-formats json -o ../datasource/kics_scan --output-name results
python -m backend.datasets.corpus_augment --scan ../datasource/kics_scan/results.json
python -m backend.datasets.v2_builder                # style-augmented v2 (not yet trained)
```

---

## Repository layout

```
semantic-drift-detection/
├── backend/
│   ├── api/                    # FastAPI app (detect / analyse / remediate / validate)
│   ├── drift_detection/        # TF parser + rule engine (Approach A)
│   ├── grounding/              # KICS/Checkov/tfsec label-authority KB builder
│   ├── datasets/               # grounded dataset builders (fixtures, corpus scan, v2)
│   ├── llm/                    # GroundedAnalyzer (Ollama) + legacy HF engine + prompts
│   ├── remediation/            # HCL patch generator (template + LLM strategies)
│   ├── validation/             # Terraform sandbox (real terraform validate)
│   ├── evaluation/             # A/B/C benchmark, metrics, plots, worked examples
│   └── utils/                  # config, logging
├── grounded_dataset/           # v0: fixture-only dataset (801 examples)
├── grounded_dataset_augmented/ # v1: + real-world corpus scan (3,128) — model trained on this
├── grounded_dataset_v2/        # v2: style-augmented, Critical-upweighted (8,559) — future work
├── deploy/ollama/              # Modelfile (GGUF goes here; not committed — 1.9 GB)
├── notebooks/                  # Colab fine-tuning notebook (Unsloth QLoRA)
├── docs/                       # FINETUNING.md, architecture notes
├── tests/                      # 516 tests (LLM/terraform mocked; no GPU needed)
└── demo_pipeline.py            # 4-stage end-to-end demo
```

Not implemented: web dashboard (API + Swagger UI serve as the interface); Docker-based
sandbox isolation (validation runs via the local Terraform CLI).

---

## Testing

```bash
pytest            # 516 tests, ~6 s — all model/terraform calls mocked
```

---

## License

MIT License — see [LICENSE](LICENSE)
