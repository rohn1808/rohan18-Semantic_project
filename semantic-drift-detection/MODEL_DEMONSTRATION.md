# Semantic Drift Detection in Infrastructure-as-Code using Large Language Models: Demonstration

**MSc Artificial Intelligence Dissertation · Rohan Gupta · Heriot-Watt University**

A model that reads a Terraform infrastructure change (before → after) and predicts
**how dangerous** it is, `Critical / High / Medium / Low`, with a confidence score.

---

## 1. The problem, in one line
Terraform declares cloud infrastructure. Real deployments *drift* from that declaration
(manual edits, misconfigurations). Standard tools detect *that* something changed, this
model judges *how severe* the change is.

---

## 2. How the model was built (5 steps)

| # | Step | What happened |
|---|------|---------------|
| 1 | **Ground the labels** | Severity labels are taken from three industry security scanners — **KICS, Checkov, tfsec** — never hand-authored. Each example's severity cites a real policy. |
| 2 | **Build the dataset** | Mined real violations from **252 AWS Terraform repositories** + policy fixtures → **8,559** labelled before/after examples. |
| 3 | **Leakage-free split** | Split by *policy family*: the test set contains **zero** policies seen in training — so scores reflect genuine generalisation, not memorisation. |
| 4 | **Train the classifier** | TF-IDF features (words + code character n-grams) over the change → **calibrated linear SVM** (4 classes). Trains in seconds on a laptop, no GPU. |
| 5 | **Evaluate honestly** | Measured on the **156 unseen-policy** test cases: macro-F1, accuracy, per-class F1, confusion matrix. |

---

## 3. The trained model & files (all on disk)

| Artefact | Path | Notes |
|---|---|---|
| **Trained model** | `backend/classifier/artifacts/severity_clf.joblib` | 16 MB — the deployable classifier |
| Model metrics | `backend/classifier/artifacts/metrics.json` | exact scores + confusion matrix |
| Model code | `backend/classifier/severity_classifier.py` | train / predict / save |
| Live demo | `demo_classifier.py` | runs the model on sample changes |
| Training data (v2) | `data/grounded_dataset_v2/` | 8,559 train · 206 eval · 156 test |
| Comparison chart | `backend/evaluation/results/figures/approach_comparison_ABCD.png` | |

The fine-tuned **LLM** (GGUF) is published on
**[Hugging Face](https://huggingface.co/rohangupta1808/semantic-drift-severity-qwen2.5-coder-3b)**.

---

## 4. Results: the numbers

### Four approaches, same leakage-free test set (n = 156)

| Approach | Method | Macro-F1 | Accuracy |
|---|---|:--:|:--:|
| A | Rule-based baseline (19 rules) | 0.178 | 0.391 |
| B | Zero-shot LLM (Qwen2.5-Coder-3B) | 0.308 | 0.487 |
| C | Fine-tuned LLM (v2) — *measured benchmark* | 0.499 | **0.782** |
| **D** | **Severity classifier (this model, runs locally)** | **0.563** | 0.500 |

- **Fine-tuning answered the accuracy concern:** the LLM went from ~50% → **78%** accuracy.
- **The classifier has the best balanced score** (macro-F1 0.563) and runs on a laptop in
  seconds with no GPU.
- **Complementary strengths:** the LLM wins on accuracy, the classifier wins on balance.

### Classifier: per-class F1 (Approach D)
| Class | F1 |
|---|:--:|
| Critical | 0.667 |
| High | 0.609 |
| Medium | 0.460 |
| Low | 0.517 |

### Classifier: confusion matrix (rows = true, cols = predicted)
| | Critical | High | Medium | Low |
|---|:--:|:--:|:--:|:--:|
| **Critical** | 1 | 0 | 0 | 1 |
| **High** | 0 | 7 | 3 | 1 |
| **Medium** | 0 | 4 | 32 | 41 |
| **Low** | 0 | 1 | 27 | 38 |

The Medium↔Low block (32/41 and 27/38) is the main error source, those two classes are
semantically close, and surface features can't fully separate them.

---

## 5. Comparison: bar chart

![Approach comparison](backend/evaluation/results/figures/approach_comparison_ABCD.png)

---

## 6. Live demonstration 

```bash
cd "semantic-drift-detection"
python demo_classifier.py
```

Output, the model classifying real security regressions with confidence:

```
▶ S3 bucket public-access protection switched OFF (production)
   PREDICTED SEVERITY : Medium   (confidence 96%)
▶ RDS database storage encryption removed
   PREDICTED SEVERITY : High     (confidence 66%)
▶ EBS volume encryption removed
   PREDICTED SEVERITY : High     (confidence 97%)
```

The model is strongest on **encryption / access-control drift** (it reliably flags these as
High). It is weaker on some network-rule policies, consistent with the 50% overall accuracy.

---

## 7. Why the evaluation can be trusted
- **External labels**: severities come from KICS/Checkov/tfsec, not from me, so there is no
  circular self-labelling.
- **Leakage-free**: train and test share **zero** policies *and* zero config text. The 156
  test cases are governed by policies the model never saw, so the scores measure real
  generalisation.
- **Same test set for every approach**: A, B, C and D are directly comparable.

---

## 8. Honest limitations (stated openly)
- **Absolute accuracy is modest** (~50% for the classifier). The contribution is the grounded,
  leakage-free methodology and the measured comparison, not a state-of-the-art score.
- **Critical is under-represented** (n = 2 in test) and effectively unmeasurable.
- **Medium vs Low confusion**: the classifier's biggest error source (see confusion matrix).
- **The fine-tuned LLM's 78% is a measured benchmark**; the classifier is the artefact that
  currently runs locally. A transformer classifier (CodeBERT) to push accuracy higher is the
  next step.

---

## 9. Reproduce it
```bash
# 1 · install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2 · train + evaluate the classifier (seconds, CPU)
python -m backend.classifier.severity_classifier train

# 3 · classify a single change
python -m backend.classifier.severity_classifier predict \
    --resource-type aws_ebs_volume --after-file change.tf

# 4 · live demo
python demo_classifier.py
```

---

## 10. File map
```
semantic-drift-detection/
├── backend/
│   ├── grounding/            # KICS/Checkov/tfsec → label-authority KB
│   ├── datasets/             # grounded dataset builders (v1, v2)
│   ├── classifier/           # ← the severity classifier (model D)
│   │   ├── severity_classifier.py
│   │   └── artifacts/severity_clf.joblib   ← trained model
│   └── evaluation/           # A/B/C/D benchmark + figures
├── data/
│   └── grounded_dataset_v2/      # 8,559 leakage-free labelled examples
├── demo_classifier.py        # ← live demonstration
└── MODEL_DEMONSTRATION.md     # this file
```
