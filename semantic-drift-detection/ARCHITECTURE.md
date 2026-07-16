# Project Architecture — Semantic Drift Severity Assessment in Terraform IaC

**MSc Artificial Intelligence Dissertation · Rohan Gupta · Heriot-Watt University**

This document describes the full architecture of the system: the problem, the data
pipeline, every model, how they are trained and served, the evaluation methodology, and
the measured results.

---

## 1. Overview

The system reads a **Terraform configuration change** (a `before` → `after` pair) and
predicts **how dangerous** the change is:

- a **severity class** — `Critical / High / Medium / Low`
- (LLM path) a **0–10 risk score**, the **governing security policy**, and a **CWE**

Standard drift tools (`terraform plan`, cloud drift detectors) detect *that* a resource
changed. This system adds the missing judgement: *how severe is the change, and why.*

Four independent approaches were built and compared on the **same leakage-free test set**:

| ID | Approach | Type |
|----|----------|------|
| **A** | Rule-based baseline | 19 hand-written rules |
| **B** | Zero-shot LLM | Qwen2.5-Coder-3B, no fine-tuning |
| **C** | Fine-tuned LLM | Qwen2.5-Coder-3B + LoRA |
| **D** | Severity classifier | TF-IDF + calibrated linear SVM |

---

## 2. High-level architecture

```
  Terraform scanners (KICS · Checkov · tfsec/Trivy)         252 AWS Terraform repos
              │  policies + severities                                │  real .tf files
              ▼                                                       ▼
     ┌──────────────────────┐                          ┌───────────────────────────┐
     │  Grounding KB         │  ── label authority ──▶  │  Corpus scan (KICS)        │
     │  (881 policies)       │                          │  35,657 findings           │
     └──────────────────────┘                          └───────────────────────────┘
              │                                                       │
              └───────────────────────┬───────────────────────────────┘
                                      ▼
                        ┌──────────────────────────────┐
                        │  Grounded datasets (v0/v1/v2) │  policy-disjoint, leakage-free
                        │  before/after → severity      │
                        └──────────────────────────────┘
                                      │
             ┌────────────────────────┼─────────────────────────┐
             ▼                        ▼                          ▼
   ┌──────────────────┐   ┌───────────────────────┐   ┌──────────────────────┐
   │ A · Rule engine  │   │ B/C · LLM (Qwen-3B)   │   │ D · Classifier       │
   │ (baseline)       │   │ LoRA → GGUF → Ollama  │   │ TF-IDF + SVM         │
   └──────────────────┘   └───────────────────────┘   └──────────────────────┘
             │                        │                          │
             └────────────────────────┼──────────────────────────┘
                                      ▼
                        ┌──────────────────────────────┐
                        │  Evaluation framework         │  macro-F1 · accuracy · risk MAE
                        │  (A/B/C/D, same test set)     │
                        └──────────────────────────────┘

  LLM serving path:  detect → analyse (Ollama) → remediate → `terraform validate`
  API:               FastAPI  →  /health · /docs · /api/v1/*
```

---

## 3. Grounding layer — the label authority

Severity labels are **not hand-authored**. They are sourced from three independent,
industry-standard IaC security scanners, so every label cites an external policy:

| Source | Role | Contribution |
|--------|------|--------------|
| **KICS** (Checkmarx) | severity authority | 340 AWS Terraform policies with severity, 0–10 risk score, CWE, and labelled violating/compliant `.tf` fixtures |
| **Checkov** (Prisma Cloud) | coverage / rationale | 366 policy definitions (resource coverage + rationale) |
| **tfsec / Trivy** (Aqua) | severity cross-check | 175 checks (severity + remediation text) |

The three are parsed into one unified **Grounding Knowledge Base** (`backend/grounding/`).
Each policy record: `policy_uid`, source, title, severity, category, provider,
resource types, CWE, risk score, reference URL, example fixtures.

**Why it matters:** there is no circular self-labelling — the model's targets come from an
external authority, which is what makes the evaluation defensible.

---

## 4. Data layer — grounded, leakage-free datasets

Each training example is a tuple: **`(policy, before_config, after_config, severity)`**.
Three drift directions are taught:

- **introduce** — the change creates a violation → inherits the policy's severity
- **remediate** — the change fixes a violation → `Low`
- **benign** — cosmetic change (rename/tag) → `Low`

### Dataset versions (the evolution)

| Version | Directory | Train | Eval | Test | What was added |
|---------|-----------|------:|-----:|-----:|----------------|
| **v0** | `grounded_dataset/` | 655 | 73 | 73 | KICS fixture pairs only |
| **v1** | `grounded_dataset_augmented/` | 2,766 | 206 | 156 | + real violations mined from the 252-repo corpus scan |
| **v2** | `grounded_dataset_v2/` | 8,559 | 206 | 156 | + style augmentation (resource renaming, attribute shuffling, comment variation) + Critical class up-weighted ×4 |

*(v1 and v2 share the identical 156-case test set, so their scores are directly
comparable. v0 has its own smaller 73-case test.)*

### Leakage-free split (the key methodological control)
The split is by **policy family**, not by example: each policy lands in **exactly one**
split. Verified: **zero shared policies AND zero shared config text** between train and
test. The 156 test cases are governed by policies the model **never saw in training**, so
scores measure genuine generalisation, not memorisation.

### Class distribution (train)
| | Critical | High | Medium | Low |
|---|---:|---:|---:|---:|
| v1 (2,766) | 29 | 432 | 1,223 | 1,082 |
| v2 (8,559) | 348 | 1,296 | 3,669 | 3,246 |
| **Test (156)** | **2** | **11** | **77** | **66** |

Critical is rare by nature (few Critical-severity policies exist); v2 up-weights it ×4.

---

## 5. Model layer

### 5A · Rule-based baseline (Approach A)
19 hand-written rules mapping attribute patterns to severity
(`backend/drift_detection/rule_engine.py`). Serves as the "traditional tooling" baseline.
On unseen policies it **fired on only 7.1%** of cases — fixed rule vocabularies cannot
cover the policy space.

### 5B / 5C · Large Language Model (Approaches B and C)

**Base model:** `Qwen2.5-Coder-3B-Instruct` (3.1B parameters, code-pretrained).

**Fine-tuning — LoRA / QLoRA** (`notebooks/`, Unsloth):

| Setting | Value |
|---------|-------|
| Adapter | LoRA, rank `r = 16`, `alpha = 16`, dropout 0 |
| Target modules | `q,k,v,o,gate,up,down_proj` |
| Quantisation | 4-bit (QLoRA) during training |
| Trainable params | **29,933,568 of 3,115,872,256 (0.96%)** |
| Max sequence length | 2,048 |
| Batch | 2 × grad-accum 4 = effective 8 |
| Optimiser / LR | `adamw_8bit`, `2e-4`, linear schedule, warmup 5 |
| Objective | train on the assistant answer only (prompt masked) |
| Seed | 42 |

**Prompt format (ChatML):** a system prompt casts the model as an IaC security analyst; the
user turn provides the resource type + before/after; the model returns a JSON object:
`{severity, risk_score, reasoning, impact, remediation_summary, policy_id, cwe, confidence}`.

**Deployment:** merged + quantised to **GGUF (Q4_K_M, ~2 GB)** and served locally through
**Ollama** — no cloud, no API keys (`deploy/ollama/Modelfile`, `backend/llm/grounded_analyzer.py`).

**Training runs & findings**

| Run | Epochs | Train loss | Val loss | Notes |
|-----|:------:|:----------:|:--------:|-------|
| v1  | 3 | — | — | trained on the v1 dataset |
| v2  | 2 | 0.0158 → 0.0109 | **1.5617 → 1.8488** | val loss rose in epoch 2 → `load_best_model_at_end` kept the epoch-1 weights |

The v2 curve is a good example of controlled training: epoch 2 began to over-fit (rising
validation loss), and the best-checkpoint selection automatically discarded it.

**LLM results (unseen-policy test, n=156):**

| Model | Macro-F1 | Accuracy | Risk MAE (0–10) |
|-------|:--------:|:--------:|:---------------:|
| B · zero-shot | 0.308 | 0.487 | 2.10 |
| C · fine-tuned **v1** | 0.347 | 0.500 | 1.89 |
| C · fine-tuned **v2** | **0.499** | **0.782** | **1.08** |

v2 per-class F1: Critical 0.00 · High 0.33 · Medium 0.84 · Low 0.82. Fine-tuning lifted
accuracy from ~50% to **78%**, and cut the risk error nearly in half.

### 5D · Severity classifier (Approach D)

A lightweight, laptop-trainable alternative that predicts severity directly — no
generation, no GPU, no Ollama (`backend/classifier/severity_classifier.py`).

**Input text:** `resource_type` + `[AFTER]` after-config + `[ADDED]/[REMOVED]` diff lines.

**Features:** a `FeatureUnion` of
- word TF-IDF — 1–2 grams, `min_df=2`, sublinear, code-aware token pattern
- character TF-IDF — `char_wb` 3–5 grams, `min_df=3`, sublinear

(~130k features total.)

**Classifier:** `CalibratedClassifierCV(LinearSVC(class_weight="balanced"), cv=3)` — the
calibration wrapper gives usable class probabilities (a confidence score). Trains in
seconds on CPU.

**Result (v2 dataset · 156-case unseen-policy test):** macro-F1 **0.563**, accuracy
**0.500**, per-class F1 Critical 0.667 · High 0.609 · Medium 0.460 · Low 0.517. The
classifier is trained on the same **v2** dataset as the best LLM, so both models share a
single training corpus.

---

## 6. Serving & pipeline layer

**FastAPI** (`backend/api/`) exposes: `/health`, `/api/v1/info`, `/docs` (Swagger), and
`/api/v1/{detect, analyse, remediate, validate}`.

**End-to-end pipeline (LLM path)** — `demo_pipeline.py`:

```
1. DETECT     parse config vs. state → identify the changed attribute
2. ANALYSE    fine-tuned model (Ollama) → severity · risk · policy · CWE
3. REMEDIATE  generate an HCL patch
4. VALIDATE   real `terraform validate` in a sandbox
```

**Classifier path** — `demo_classifier.py`: load the saved model → predict severity +
confidence on any change, instantly.

---

## 7. Results summary — all approaches (unseen-policy test, n=156)

| Approach | Method | Macro-F1 | Accuracy |
|----------|--------|:--------:|:--------:|
| A | Rule-based baseline | 0.178 | 0.391 |
| B | Zero-shot LLM | 0.308 | 0.487 |
| C | Fine-tuned LLM (v2) | 0.499 | **0.782** |
| **D** | **Severity classifier (v2)** | **0.563** | 0.500 |

**Headline findings**
- Rules do not generalise (7.1% coverage); LLM reasoning beats them by a wide margin.
- Fine-tuning lifted LLM accuracy **50% → 78%**.
- The classifier gives the **best balanced score** (macro-F1 0.563) and runs on a laptop.
- LLM vs classifier is a genuine trade-off: the LLM wins accuracy (nails common Medium/Low),
  the classifier wins balance (best on rare High/Critical).

---

## 8. Honest limitations
- Absolute accuracy is modest; the contribution is the grounded, leakage-free methodology
  and the measured multi-approach comparison — not a state-of-the-art single number.
- **Critical** is under-represented in the test set (n=2) and hard to measure reliably.
- The classifier confuses **Medium vs Low** (semantically close for surface features).
- The LLM under-calls severity on out-of-distribution formatting; v2's style augmentation
  targets exactly this.

---

## 9. Technology stack

| Layer | Tools |
|-------|-------|
| Language / runtime | Python 3.11+ |
| Grounding / data | KICS, Checkov, tfsec/Trivy; custom parsers |
| LLM training | Unsloth, PyTorch, PEFT/LoRA, TRL, bitsandbytes (Google Colab / Kaggle T4) |
| LLM serving | GGUF (Q4_K_M) via Ollama |
| Classifier | scikit-learn (TF-IDF, LinearSVC, calibration) |
| API | FastAPI + Uvicorn (auto Swagger docs) |
| Validation | Terraform CLI (`terraform validate`) |
| Evaluation | scikit-learn metrics, matplotlib figures |

---

## 10. Directory structure

```
semantic-drift-detection/
├── backend/
│   ├── grounding/            # KICS/Checkov/tfsec → unified label-authority KB
│   ├── datasets/             # grounded dataset builders (v0 fixtures, v1 corpus, v2 augmented)
│   ├── drift_detection/      # Terraform parser + rule engine (Approach A)
│   ├── llm/                  # GroundedAnalyzer — fine-tuned model via Ollama (B/C)
│   ├── classifier/           # severity classifier (Approach D)  ← trained model + code
│   ├── remediation/          # HCL patch generator
│   ├── validation/           # Terraform sandbox (real `terraform validate`)
│   ├── evaluation/           # A/B/C/D benchmark, metrics, figures
│   ├── api/                  # FastAPI app
│   └── utils/                # config, logging
├── grounded_dataset/         # v0 (655)
├── grounded_dataset_augmented/  # v1 (2,766) — best classifier + first LLM
├── grounded_dataset_v2/      # v2 (8,559) — best LLM
├── deploy/ollama/            # Modelfile (GGUF → Ollama)
├── notebooks/                # LoRA fine-tuning notebooks (Colab / Kaggle) + CodeBERT script
├── demo_pipeline.py          # 4-stage LLM pipeline demo
├── demo_classifier.py        # live classifier demo
├── ARCHITECTURE.md           # this document
└── MODEL_DEMONSTRATION.md    # demonstration guide
```

---

## 11. Reproducibility

```bash
# environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# grounding + datasets (optional — rebuild from scanners)
python -m backend.grounding.build_kb
python -m backend.datasets.grounded_builder
python -m backend.datasets.corpus_augment --scan ../datasource/kics_scan/results.json

# classifier (seconds, CPU) — trains on v1, evaluates on the unseen-policy test
python -m backend.classifier.severity_classifier train
python demo_classifier.py

# LLM (Google Colab / Kaggle T4) — see notebooks/, then serve via Ollama
```

Every reported number is reproducible from the committed code and datasets on the same
leakage-free splits.
```
