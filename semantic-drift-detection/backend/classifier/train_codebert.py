"""
CodeBERT severity classifier (Approach D+), a code-pretrained transformer with a
4-class head, fine-tuned locally on Apple Silicon (MPS). Predicts drift severity
directly (no generation, no GGUF, no Ollama).

Trained/evaluated on the same grounded, leakage-free (policy-disjoint) splits as the
LLM, so accuracy and macro-F1 are directly comparable to Approaches A/B/C.

    python -m backend.classifier.train_codebert --epochs 3 --smoke   # quick pipeline test
    python -m backend.classifier.train_codebert --epochs 3           # full run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

LABELS = ["Critical", "High", "Medium", "Low"]
L2I = {l: i for i, l in enumerate(LABELS)}
_ROOT = Path(__file__).resolve().parents[2]
_DATA = _ROOT / "data/grounded_dataset_v2"
_OUT = Path(__file__).resolve().parent / "artifacts" / "codebert"
MODEL_NAME = "microsoft/codebert-base"


def _text(r: dict) -> str:
    return f"{r.get('resource_type','')}\n{r.get('after_config','')}"


def _load(path: Path, n: int | None = None) -> tuple[list[str], list[int]]:
    rows = [json.loads(l) for l in path.open()]
    if n:
        rows = rows[:n]
    return [_text(r) for r in rows], [L2I[r["severity"]] for r in rows]


class DriftDS(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tok, max_len=512):
        self.enc = tok(texts, truncation=True, max_length=max_len)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = self.labels[i]
        return item


def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        "accuracy": accuracy_score(p.label_ids, preds),
        "macro_f1": f1_score(p.label_ids, preds, average="macro",
                             labels=list(range(4)), zero_division=0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--smoke", action="store_true", help="tiny subset, 1 epoch, API test")
    args = ap.parse_args()

    n = 200 if args.smoke else None
    epochs = 1 if args.smoke else args.epochs

    print(f"Loading CodeBERT tokenizer + model ({MODEL_NAME})...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=4,
        id2label={i: l for l, i in L2I.items()}, label2id=L2I,
    )

    xtr, ytr = _load(_DATA / "train.jsonl", n)
    xev, yev = _load(_DATA / "eval.jsonl", n)
    xte, yte = _load(_DATA / "test.jsonl")
    print(f"train={len(ytr)}  eval={len(yev)}  test={len(yte)}", flush=True)

    tr_ds, ev_ds, te_ds = (DriftDS(xtr, ytr, tok), DriftDS(xev, yev, tok), DriftDS(xte, yte, tok))

    targs = TrainingArguments(
        output_dir=str(_OUT),
        num_train_epochs=epochs,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=16,
        learning_rate=args.lr,
        warmup_ratio=0.06,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        logging_steps=25,
        save_total_limit=1,
        report_to="none",
    )
    trainer = Trainer(
        model=model, args=targs,
        train_dataset=tr_ds, eval_dataset=ev_ds,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics,
    )

    print("=== TRAINING START ===", flush=True)
    trainer.train()

    print("\n=== FINAL EVALUATION ON UNSEEN-POLICY TEST SET ===", flush=True)
    out = trainer.predict(te_ds)
    preds = np.argmax(out.predictions, axis=1)
    acc = accuracy_score(yte, preds)
    mf1 = f1_score(yte, preds, average="macro", labels=list(range(4)), zero_division=0)
    print(f"Accuracy : {acc:.3f}")
    print(f"Macro-F1 : {mf1:.3f}\n")
    print(classification_report(yte, preds, labels=list(range(4)), target_names=LABELS, zero_division=0))

    if not args.smoke:
        trainer.save_model(str(_OUT / "best"))
        tok.save_pretrained(str(_OUT / "best"))
        (_OUT / "metrics.json").write_text(json.dumps(
            {"model": "codebert-base", "accuracy": round(acc, 4), "macro_f1": round(mf1, 4),
             "n_test": len(yte)}, indent=2))
        print(f"\nSaved model -> {_OUT / 'best'}")


if __name__ == "__main__":
    main()
