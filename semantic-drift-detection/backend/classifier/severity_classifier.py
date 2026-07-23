"""
Severity classifier (Approach D), a lightweight, locally-trainable alternative to
the generative LLM. Takes a Terraform before/after change and predicts the drift
severity (Critical / High / Medium / Low) directly, with a calibrated confidence.

No GPU, no Ollama, no quantisation: TF-IDF features over the config + change, fed to
a calibrated linear SVM. Trains in seconds on CPU and is fully reproducible.

Trained and evaluated on the same grounded, leakage-free splits as the LLM
(policy-disjoint train/test), so the numbers are directly comparable to A/B/C.

Usage
-----
    python -m backend.classifier.severity_classifier train      # fit + evaluate + save
    python -m backend.classifier.severity_classifier predict --after-file some.tf
"""

from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from backend.utils.logger import get_logger

logger = get_logger(__name__)

LABELS = ["Critical", "High", "Medium", "Low"]
_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_DATA = _ROOT / "data/grounded_dataset_v2"
_DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "severity_clf.joblib"


def _diff(before: str, after: str) -> tuple[str, str]:
    """Added / removed lines between the two configs (encodes the *change*, not just state)."""
    b, a = (before or "").splitlines(), (after or "").splitlines()
    ud = list(difflib.unified_diff(b, a, n=0))
    added = " ".join(l[1:] for l in ud if l.startswith("+") and not l.startswith("+++"))
    removed = " ".join(l[1:] for l in ud if l.startswith("-") and not l.startswith("---"))
    return added, removed


def featurize(resource_type: str, before_config: str, after_config: str) -> str:
    """One text blob: resource type + current state + what changed."""
    added, removed = _diff(before_config, after_config)
    return (
        f"{resource_type}\n[AFTER]\n{after_config}"
        f"\n[ADDED]\n{added}\n[REMOVED]\n{removed}"
    )


def _row_text(r: dict) -> str:
    return featurize(r.get("resource_type", ""), r.get("before_config", ""), r.get("after_config", ""))


def _load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open()]


def build_pipeline(C: float = 0.5) -> Pipeline:
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=r"[A-Za-z0-9_./]+")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    # CalibratedClassifierCV wraps the linear SVM so predict_proba gives a usable confidence.
    clf = CalibratedClassifierCV(LinearSVC(class_weight="balanced", C=C), cv=3)
    return Pipeline([("features", features), ("clf", clf)])


def train(data_dir: Path = _DEFAULT_DATA, model_out: Path = _DEFAULT_MODEL) -> dict:
    train_rows, test_rows = _load(data_dir / "train.jsonl"), _load(data_dir / "test.jsonl")
    x_train, y_train = [_row_text(r) for r in train_rows], [r["severity"] for r in train_rows]
    x_test, y_test = [_row_text(r) for r in test_rows], [r["severity"] for r in test_rows]

    pipe = build_pipeline()
    pipe.fit(x_train, y_train)
    pred = list(pipe.predict(x_test))

    macro_f1 = f1_score(y_test, pred, labels=LABELS, average="macro", zero_division=0)
    accuracy = accuracy_score(y_test, pred)
    report = classification_report(y_test, pred, labels=LABELS, zero_division=0, output_dict=True)
    cm = confusion_matrix(y_test, pred, labels=LABELS).tolist()

    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, model_out)

    metrics = {
        "approach": "D · severity classifier (calibrated linear SVM, TF-IDF)",
        "train_dir": str(data_dir.name),
        "n_train": len(train_rows),
        "n_test": len(test_rows),
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(accuracy, 4),
        "per_class_f1": {c: round(report[c]["f1-score"], 4) for c in LABELS},
        "confusion_matrix": {"labels": LABELS, "matrix": cm},
        "model_path": str(model_out),
    }
    (model_out.parent / "metrics.json").write_text(json.dumps(metrics, indent=2))
    logger.info("classifier_trained", macro_f1=round(macro_f1, 3), accuracy=round(accuracy, 3),
                model=str(model_out))
    return metrics


def load_model(model_path: Path = _DEFAULT_MODEL) -> Pipeline:
    return joblib.load(model_path)


def predict(pipe: Pipeline, resource_type: str, before_config: str, after_config: str) -> dict:
    text = featurize(resource_type, before_config, after_config)
    severity = str(pipe.predict([text])[0])
    proba = pipe.predict_proba([text])[0]
    classes = list(pipe.classes_)
    confidence = float(proba[classes.index(severity)])
    return {"severity": severity, "confidence": round(confidence, 3),
            "probabilities": {c: round(float(p), 3) for c, p in zip(classes, proba)}}


def main() -> None:
    ap = argparse.ArgumentParser(description="Drift severity classifier (Approach D)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="fit + evaluate + save")
    t.add_argument("--data-dir", type=Path, default=_DEFAULT_DATA)
    t.add_argument("--model-out", type=Path, default=_DEFAULT_MODEL)

    p = sub.add_parser("predict", help="classify one change")
    p.add_argument("--resource-type", default="")
    p.add_argument("--before-file", type=Path)
    p.add_argument("--after-file", type=Path, required=True)
    p.add_argument("--model", type=Path, default=_DEFAULT_MODEL)

    args = ap.parse_args()
    if args.cmd == "train":
        m = train(args.data_dir, args.model_out)
        print("\n" + "=" * 60)
        print(f"APPROACH D, SEVERITY CLASSIFIER  (train={m['train_dir']}, unseen-policy test)")
        print("=" * 60)
        print(f"Macro-F1 : {m['macro_f1']:.3f}")
        print(f"Accuracy : {m['accuracy']:.3f}")
        print(f"Per-class F1: " + "  ".join(f"{k} {v:.2f}" for k, v in m["per_class_f1"].items()))
        print(f"\nSaved model  -> {m['model_path']}")
        print(f"Saved metrics-> {Path(m['model_path']).parent / 'metrics.json'}")
    else:
        pipe = load_model(args.model)
        before = args.before_file.read_text() if args.before_file else ""
        after = args.after_file.read_text()
        print(json.dumps(predict(pipe, args.resource_type, before, after), indent=2))


if __name__ == "__main__":
    main()
