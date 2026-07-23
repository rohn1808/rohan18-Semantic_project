# Fine-Tuning Guide — Approach C (Qwen2.5-Coder-3B → Ollama)

End-to-end workflow to produce the fine-tuned drift-analysis model. Training runs on a
cloud GPU (the 3B model does not fit an 8 GB M1); inference runs locally via Ollama.

```
data/grounded_dataset_augmented/*.chat.jsonl  →  Colab/Unsloth LoRA  →  GGUF (Q4_K_M)  →  Ollama  →  local eval
```

## Prerequisites
- The dataset built by the dataset builders (train on `data/grounded_dataset_augmented/`; `data/grounded_dataset_v2/` is the style-augmented upgrade).
- A Google account (free Colab T4 GPU) for training.
- [Ollama](https://ollama.com) installed locally for inference.

## 1 · Train (Colab)
1. Open `notebooks/02_qwen_coder_finetune_colab.ipynb` in Colab.
2. `Runtime ▸ Change runtime type ▸ T4 GPU`.
3. Run all cells. When prompted, upload:
   `data/grounded_dataset_augmented/train.chat.jsonl`, `eval.chat.jsonl`, `test.chat.jsonl`.
4. The notebook trains the LoRA adapter, prints **test-set macro-F1 + risk MAE** (Approach C
   result, measured on *unseen* policies), and exports a GGUF.
5. Download `semantic-drift-q4.gguf`.

Config to vary for your ablation: `num_train_epochs`, LoRA `r`, and the base model
(`Qwen2.5-Coder-1.5B` vs `3B`) → gives you the size/epochs sweep for the dissertation.

## 2 · Package for Ollama (local)
```bash
# put semantic-drift-q4.gguf into deploy/ollama/
cd semantic-drift-detection/deploy/ollama
ollama create semantic-drift -f Modelfile
ollama run semantic-drift        # quick manual smoke test
```

## 3 · Evaluate locally
```bash
cd semantic-drift-detection
python -m backend.evaluation.ollama_eval --model semantic-drift \
    --dataset data/grounded_dataset_augmented/test.chat.jsonl
```
Reports macro-F1, accuracy, per-class F1, and 0–10 risk MAE using the same metrics module as
the A/B/C benchmark — so Approach C is directly comparable to the rule-based and zero-shot runs.

## Notes / expectations
- The test split is **policy-disjoint** (unseen policies) — expect honest scores, likely below
  the aspirational F1 > 0.87. That is the correct, defensible baseline.
- `Critical` is the weakest class (few training examples). To strengthen: augment the dataset by
  scanning the real `datasource/` repos with KICS/Checkov, then retrain and report the delta.
- Library versions drift; if a Colab cell errors on `SFTConfig`/`trl`, pin per Unsloth's current
  README (`unsloth[colab-new]`).
