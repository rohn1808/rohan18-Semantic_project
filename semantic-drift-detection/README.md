# Semantic Drift Detection in Infrastructure-as-Code using Large Language Models

**MSc Artificial Intelligence Dissertation · Rohan Gupta · Heriot-Watt University**

A system that reads a **Terraform configuration change** (`before` → `after`) and predicts
**how dangerous** it is, `Critical / High / Medium / Low`, with grounded, leakage-free
evaluation. Standard tools detect *that* infrastructure drifted; this project judges *how
severe the drift is, and why.*

> Full technical detail: **[ARCHITECTURE.md](ARCHITECTURE.md)** · demonstration guide:
> **[MODEL_DEMONSTRATION.md](MODEL_DEMONSTRATION.md)** · fine-tuned model:
> **[Hugging Face](https://huggingface.co/rohangupta1808/semantic-drift-severity-qwen2.5-coder-3b)**

---

## What this is

Four independent approaches were built and compared on the **same leakage-free test set**
(156 cases whose governing policies are **never seen in training**):

| ID | Approach | Type |
|----|----------|------|
| **A** | Rule-based baseline | 19 hand-written rules |
| **B** | Zero-shot LLM | Qwen2.5-Coder-3B, no fine-tuning |
| **C** | Fine-tuned LLM | Qwen2.5-Coder-3B + LoRA (severity + 0–10 risk + policy + CWE) |
| **D** | Severity classifier | TF-IDF + calibrated linear SVM (laptop, no GPU) |

---

## Results: approach comparison (unseen-policy test, n = 156)

| Approach | Method | Macro-F1 | Accuracy |
|----------|--------|:--------:|:--------:|
| A | Rule-based baseline | 0.178 | 0.391 |
| B | Zero-shot LLM | 0.308 | 0.487 |
| C | Fine-tuned LLM (v2) | 0.499 | **0.782** |
| **D** | **Severity classifier** | **0.563** | 0.500 |

![Approach comparison](backend/evaluation/results/figures/approach_comparison_ABCD.png)

**Headline findings**
- **Rules don't generalise**: the baseline fired on only **7.1%** of unseen-policy cases.
- **Fine-tuning lifted LLM accuracy from ~50% → 78%** (and cut risk error nearly in half).
- The **classifier has the best balanced score** (macro-F1 0.563) and runs in seconds on a laptop.
- **LLM vs classifier is a real trade-off:** the LLM wins accuracy (common Medium/Low), the
  classifier wins balance (rare High/Critical).

---

## Evaluation per dataset (dataset evolution)

Three dataset versions were built; the LLM was re-trained and re-evaluated on each:

| Model | Dataset | Train size | Macro-F1 | Accuracy | Risk MAE |
|-------|---------|-----------:|:--------:|:--------:|:--------:|
| Fine-tuned LLM | v1 (augmented) | 2,766 | 0.347 | 0.500 | 1.89 |
| Fine-tuned LLM | v2 (style-augmented) | 8,559 | **0.499** | **0.782** | **1.08** |
| Classifier | v2 | 8,559 | 0.563 | 0.500 | — |

The v2 style augmentation (formatting variation + Critical up-weighting) measurably improved
the **LLM** (0.347 → 0.499 macro-F1; 50% → 78% accuracy).

---

## How the labels stay honest (grounding)

Severity labels are **not hand-authored**: they come from three industry security scanners:

| Source | Contribution |
|--------|--------------|
| **KICS** (Checkmarx) | 340 AWS policies: severity, 0–10 risk, CWE, fixtures — the label authority |
| **Checkov** (Prisma) | 366 checks: coverage + rationale |
| **tfsec / Trivy** (Aqua) | 175 checks: severity cross-check + remediation |

No circular self-labelling, targets come from an external authority. Real violations were
also mined from a **252-repository AWS Terraform corpus** (35,657 scanner findings).

---

## The datasets (leakage-free)

| Version | Dir | Train | Eval | Test | Added |
|---------|-----|------:|-----:|-----:|-------|
| v0 | `data/grounded_dataset/` | 655 | 73 | 73 | KICS fixtures |
| v1 | `data/grounded_dataset_augmented/` | 2,766 | 206 | 156 | + real corpus violations |
| v2 | `data/grounded_dataset_v2/` | 8,559 | 206 | 156 | + style augmentation, Critical ×4 |

**Split by policy family**: each policy lands in exactly one split. Verified **zero shared
policies and zero shared config text** between train and test, so scores reflect genuine
generalisation to unseen policies.

---

## The models (summary)

- **LLM (B/C):** `Qwen2.5-Coder-3B-Instruct`, LoRA (`r=16`, 0.96% params trainable), trained
  with Unsloth, exported to **GGUF (Q4_K_M, ~2 GB)**, served locally via **Ollama**. Returns
  severity + 0–10 risk + governing policy + CWE. The quantised model is published on
  **[Hugging Face](https://huggingface.co/rohangupta1808/semantic-drift-severity-qwen2.5-coder-3b)**.
- **Classifier (D):** word + character TF-IDF over `resource_type` + after-config + diff →
  `CalibratedClassifierCV(LinearSVC)`. Predicts severity + a confidence, in seconds on CPU.

See **[ARCHITECTURE.md](ARCHITECTURE.md)** for full configs, training curves and the pipeline.

---

## Quickstart: the classifier (fastest, no GPU)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# train + evaluate the classifier (seconds, CPU)
python -m backend.classifier.severity_classifier train

# live demo: classify real security regressions
python demo_classifier.py
```

### The LLM pipeline (optional, needs Ollama)
```bash
uvicorn backend.api.main:app --port 8000     # API + Swagger at /docs
python demo_pipeline.py --test-id gd_00416   # detect → analyse → remediate → terraform validate
```

---

## Honest limitations
- Absolute accuracy is modest; the contribution is the **grounded, leakage-free methodology**
  and the **measured multi-approach comparison**, not a single state-of-the-art score.
- **Critical** is under-represented in test (n=2) and hard to measure reliably.
- The classifier confuses **Medium vs Low** (semantically close for surface features).
- The LLM under-calls severity on out-of-distribution formatting.

---

## Repository layout

```
semantic-drift-detection/
├── backend/
│   ├── grounding/      # KICS/Checkov/tfsec → label-authority KB
│   ├── datasets/       # grounded dataset builders (v0/v1/v2)
│   ├── drift_detection/# Terraform parser + rule engine (A)
│   ├── llm/            # fine-tuned model via Ollama (B/C)
│   ├── classifier/     # severity classifier (D)
│   ├── remediation/    # HCL patch generator
│   ├── validation/     # terraform validate sandbox
│   ├── evaluation/     # A/B/C/D benchmark + figures
│   └── api/            # FastAPI app
├── data/              # datasets v0 / v1 / v2 + synthetic
├── deploy/ollama/      # Modelfile (GGUF → Ollama)
├── notebooks/          # LoRA fine-tuning notebooks
├── demo_classifier.py  # live classifier demo
├── demo_pipeline.py    # 4-stage LLM pipeline demo
├── ARCHITECTURE.md     # full technical architecture
└── MODEL_DEMONSTRATION.md
```

---

## License
MIT License, see [LICENSE](LICENSE)
