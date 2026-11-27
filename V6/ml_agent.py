"""Predictive Intelligence tools (updated). Labels are treated as provided targets, not ground truth.

Changes vs the first V6: profiling is REQUIRED before training, at least 10 reviews per class are needed,
per-class precision/recall/F1 for the negative class, a majority-class baseline, cautions, and results are
saved to models/metrics.json so the status survives an app restart."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

MODEL_DIR = Path(__file__).resolve().parent / "models"
METRICS_FILE = MODEL_DIR / "metrics.json"
MIN_PER_CLASS = 10
MODELS = {}
_PROFILED = {"sig": None}


def _sig(rows):
    """Fingerprint of the analysed data, so training can check it matches what was profiled."""
    h = hashlib.sha256()
    for f, s in zip(rows["feedback"].astype(str), rows["sentiment"].astype(str)):
        h.update((f + "|" + s + "\n").encode("utf-8", "ignore"))
    return h.hexdigest()


def load_results():
    try:
        return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _targets(rows, task):
    if "sentiment" not in rows.columns:
        raise ValueError("Analysed data has no 'sentiment' column. Run feedback analysis first.")
    labels = rows["sentiment"].astype(str).str.strip().str.lower()
    if task == "binary":
        y = labels.map(lambda x: "negative" if x == "negative" else ("non_negative" if x in ("positive", "neutral", "mixed") else None))
    else:
        y = labels.where(labels.isin(["positive", "neutral", "negative"]), None)
    valid = y.notna() & rows["feedback"].fillna("").astype(str).str.strip().ne("")
    return rows.loc[valid, "feedback"].astype(str), y.loc[valid]


def _profile_task(rows, task):
    _, y = _targets(rows, task)
    counts = {str(k): int(v) for k, v in y.value_counts().items()}
    need = ["negative", "non_negative"] if task == "binary" else ["negative", "neutral", "positive"]
    small = {c: counts.get(c, 0) for c in need if counts.get(c, 0) < MIN_PER_CLASS}
    return {"usable_rows": int(len(y)), "class_counts": counts, "trainable": not small,
            "reason": None if not small else f"Classes below the minimum of {MIN_PER_CLASS} reviews each: {small}"}


def profile_dataset(rows):
    if rows is None or len(rows) == 0:
        return {"ready": False, "reason": "Run feedback analysis first; the dataset is empty."}
    if "sentiment" not in rows.columns:
        return {"ready": False, "reason": "Sentiment column is missing. Run feedback analysis first."}
    _PROFILED["sig"] = _sig(rows)
    dups = int(rows["feedback"].astype(str).str.lower().duplicated().sum())
    return {"rows": int(len(rows)), "label_counts": {str(k): int(v) for k, v in rows["sentiment"].astype(str).str.lower().value_counts().items()},
            "binary": _profile_task(rows, "binary"), "multiclass": _profile_task(rows, "multiclass"),
            "duplicate_texts": dups,
            "label_warning": "These targets are machine-generated sentiment labels (e.g. VADER/Azure), not human-verified ground truth."}


def train_models(rows, task="binary"):
    if task not in ("binary", "multiclass"):
        raise ValueError("task must be 'binary' or 'multiclass'")
    if _PROFILED["sig"] is None or _PROFILED["sig"] != _sig(rows):
        return {"trained": False, "task": task,
                "reason": "Refused: click 'Profile dataset' first (profiling is required, and the data must not have changed since)."}
    X, y = _targets(rows, task)
    prof = _profile_task(rows, task)
    if not prof["trainable"]:
        return {"trained": False, "task": task, "reason": "Training deferred. " + prof["reason"], "class_counts": prof["class_counts"]}
    counts = y.value_counts()
    folds = min(5, int(counts.min()))
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    tf = lambda: TfidfVectorizer(ngram_range=(1, 2), max_features=20000, stop_words="english")
    estimators = {
        "Logistic Regression": Pipeline([("tfidf", tf()), ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
        "Random Forest": Pipeline([("tfidf", tf()), ("model", RandomForestClassifier(n_estimators=250, random_state=42, class_weight="balanced_subsample"))]),
    }
    labels = sorted(y.unique().tolist())
    baseline = round(float(counts.max() / len(y)), 4)
    MODEL_DIR.mkdir(exist_ok=True)
    reports = {}
    for name, est in estimators.items():
        pred = cross_val_predict(est, X, y, cv=cv)
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
        rep = {"accuracy": round(float(accuracy_score(y, pred)), 4), "precision_weighted": round(float(p), 4),
               "recall_weighted": round(float(r), 4), "f1_weighted": round(float(f), 4),
               "confusion_matrix": confusion_matrix(y, pred, labels=labels).tolist(), "labels": labels,
               "cv_folds": folds, "evaluation": "Stratified cross-validation predictions"}
        pe, re_, fe, _ = precision_recall_fscore_support(y, pred, labels=["negative"], zero_division=0)
        rep.update(precision_negative=round(float(pe[0]), 4), recall_negative=round(float(re_[0]), 4), f1_negative=round(float(fe[0]), 4))
        if task == "binary":
            proba = cross_val_predict(est, X, y, cv=cv, method="predict_proba")
            cls = sorted(y.unique())
            rep["roc_auc"] = round(float(roc_auc_score((y == "negative").astype(int), proba[:, cls.index("negative")])), 4)
        rep["beats_baseline"] = rep["accuracy"] > baseline
        est.fit(X, y)
        MODELS[(task, name)] = est
        joblib.dump(est, MODEL_DIR / f"{task}_{name.lower().replace(' ', '_')}.joblib")
        reports[name] = rep
    cautions = []
    if not all(r["beats_baseline"] for r in reports.values()):
        cautions.append(f"At least one model does not beat the majority-class baseline accuracy ({baseline}); it has learned little.")
    if max(r["accuracy"] for r in reports.values()) >= 0.98:
        cautions.append("Near-perfect scores usually mean easy, repetitive or template-like text; do not read them as real-world accuracy.")
    if len(y) < 100:
        cautions.append(f"Only {len(y)} reviews: cross-validation estimates are unstable.")
    result = {"trained": True, "task": task, "rows": int(len(y)), "class_counts": {str(k): int(v) for k, v in counts.items()},
              "majority_class_baseline_accuracy": baseline, "models": reports, "cautions": cautions,
              "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              "warning": "Scores measure agreement with the supplied labels. Machine-generated labels do not establish accuracy against human sentiment."}
    saved = load_results()
    saved[task] = result
    METRICS_FILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return result


def get_model_status():
    saved = load_results()
    return {"trained_tasks": {t: {"trained_at": r["trained_at"], "rows": r["rows"]} for t, r in saved.items()},
            "evaluations": {t: r["models"] for t, r in saved.items()}}


def predict_customer_feedback(text, task="binary", model_name="Logistic Regression"):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Enter a non-empty customer review.")
    if task not in ("binary", "multiclass") or model_name not in ("Logistic Regression", "Random Forest"):
        raise ValueError("Unknown task or model.")
    model = MODELS.get((task, model_name))
    if model is None:
        path = MODEL_DIR / f"{task}_{model_name.lower().replace(' ', '_')}.joblib"
        if path.exists():
            model = joblib.load(path)
            MODELS[(task, model_name)] = model
    if model is None:
        return {"predicted": False, "reason": f"Train {task} models first."}
    probs = model.predict_proba([text])[0]
    classes = [str(c) for c in model.classes_]
    order = np.argsort(probs)[::-1]
    conf = float(probs[order[0]])
    second = float(probs[order[1]]) if len(order) > 1 else 0.0
    unseen = not (set(model.named_steps["tfidf"].build_analyzer()(text)) & set(model.named_steps["tfidf"].vocabulary_))
    return {"predicted": True, "task": task, "model": model_name, "prediction": classes[int(order[0])],
            "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)}, "confidence": round(conf, 4),
            "uncertainty": "high" if conf < 0.60 or conf - second < 0.15 or unseen else "moderate" if conf < 0.75 else "lower",
            "note": "No word of this review was seen in training." if unseen else None,
            "warning": "Prediction is a model estimate trained against the dataset labels, not a verified customer truth."}
