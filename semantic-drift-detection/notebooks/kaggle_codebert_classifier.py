# ============================================================
# Semantic Drift — Severity CLASSIFIER (CodeBERT) on Kaggle GPU
# ONE self-contained cell: load data -> fine-tune -> evaluate on the
# leakage-free (unseen-policy) test set. No unsloth, no GGUF, no Ollama.
# ============================================================
import json, glob, inspect, numpy as np, torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)
from sklearn.metrics import accuracy_score, f1_score, classification_report

LABELS = ["Critical", "High", "Medium", "Low"]
L2I = {l: i for i, l in enumerate(LABELS)}

def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found under /kaggle/input — attach your dataset via Add Input"
    return hits[0]

def load(name):
    rows = [json.loads(l) for l in open(find(name))]
    X = [r["messages"][1]["content"] for r in rows]                                  # the change
    y = [L2I[json.loads(r["messages"][2]["content"])["severity"]] for r in rows]     # gold severity
    return X, y

Xtr, ytr = load("train.chat.jsonl")
Xev, yev = load("eval.chat.jsonl")
Xte, yte = load("test.chat.jsonl")
print(f"train={len(ytr)}  eval={len(yev)}  test={len(yte)}  |  GPU: {torch.cuda.is_available()}")

tok = AutoTokenizer.from_pretrained("microsoft/codebert-base")

class DS(torch.utils.data.Dataset):
    def __init__(s, X, y): s.e = tok(X, truncation=True, max_length=512); s.y = y
    def __len__(s): return len(s.y)
    def __getitem__(s, i):
        d = {k: v[i] for k, v in s.e.items()}; d["labels"] = s.y[i]; return d

model = AutoModelForSequenceClassification.from_pretrained(
    "microsoft/codebert-base", num_labels=4,
    id2label={i: l for l, i in L2I.items()}, label2id=L2I)

def metrics(p):
    pred = np.argmax(p.predictions, 1)
    return {"accuracy": accuracy_score(p.label_ids, pred),
            "macro_f1": f1_score(p.label_ids, pred, average="macro", zero_division=0)}

# robust to transformers version (eval_strategy vs evaluation_strategy)
ek = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "evaluation_strategy"
args = TrainingArguments(
    output_dir="/kaggle/working/out", num_train_epochs=4,
    per_device_train_batch_size=16, per_device_eval_batch_size=32,
    learning_rate=2e-5, warmup_ratio=0.06, weight_decay=0.01,
    logging_steps=25, save_total_limit=1, load_best_model_at_end=True,
    metric_for_best_model="accuracy", report_to="none",
    fp16=torch.cuda.is_available(), **{ek: "epoch", "save_strategy": "epoch"})

trainer = Trainer(model=model, args=args, train_dataset=DS(Xtr, ytr),
                  eval_dataset=DS(Xev, yev), data_collator=DataCollatorWithPadding(tok),
                  compute_metrics=metrics)
trainer.train()

out = trainer.predict(DS(Xte, yte)); pred = np.argmax(out.predictions, 1)
print("\n" + "=" * 55)
print(f"CODEBERT CLASSIFIER — unseen-policy test set (n={len(yte)})")
print("=" * 55)
print(f"Accuracy : {accuracy_score(yte, pred):.3f}")
print(f"Macro-F1 : {f1_score(yte, pred, average='macro', zero_division=0):.3f}\n")
print(classification_report(yte, pred, target_names=LABELS, zero_division=0))

trainer.save_model("/kaggle/working/codebert-severity")
tok.save_pretrained("/kaggle/working/codebert-severity")
print("Saved model -> /kaggle/working/codebert-severity  (download from the Output panel)")
