"""V7: Predictive Intelligence tools (scikit-learn, independent of any LLM provider).

Tasks: (1) binary negative vs non-negative, (2) three-class positive/neutral/negative.
Models: TF-IDF + Logistic Regression, TF-IDF + Random Forest.
Rules: profile before training; refuse to train when class counts are too small; every metric comes
from stratified cross-validation and is stored in models/metrics.json (never invented); labels are
treated as MACHINE-GENERATED unless the dataset says otherwise."""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from agent_core import Tool

MODEL_DIR = Path(__file__).resolve().parent / "models"
METRICS_FILE = MODEL_DIR / "metrics.json"
CLASSES3 = ["negative", "neutral", "positive"]
MIN_PER_CLASS = 10   # below this a class is too small to train and cross-validate honestly
UNCERTAIN_BELOW = 0.60

SYSTEM = (
    "You are a Predictive Intelligence agent for customer-feedback sentiment models. Rules: always call "
    "profile_dataset before any training; train binary and three-class models independently; if a tool "
    "says training was refused or deferred, report that and do not work around it; report ONLY metrics "
    "returned by evaluate_models or get_model_status, never invent or estimate metrics; when predicting, "
    "report probabilities and say when the prediction is uncertain; always state that labels are "
    "machine-generated unless the profile says human_verified."
)


def _pipelines():
    tfidf = lambda: TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    return {
        "logistic_regression": Pipeline([("tfidf", tfidf()), ("clf", LogisticRegression(
            max_iter=1000, class_weight="balanced"))]),
        "random_forest": Pipeline([("tfidf", tfidf()), ("clf", RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced"))]),
    }


def load_metrics():
    if METRICS_FILE.exists():
        try:
            return json.loads(METRICS_FILE.read_text(encoding="utf-8"))
        except ValueError:
            return {}
    return {}


def _save_metrics(m):
    MODEL_DIR.mkdir(exist_ok=True)
    METRICS_FILE.write_text(json.dumps(m, indent=2), encoding="utf-8")


def clean_labelled(df):
    """Keep rows with text and one of the three sentiment classes. Returns (df, dropped_count)."""
    d = df.copy()
    d["feedback"] = d["feedback"].fillna("").astype(str).str.strip()
    d["sentiment"] = d["sentiment"].astype(str).str.lower().str.strip()
    ok = d[(d["feedback"] != "") & d["sentiment"].isin(CLASSES3)].reset_index(drop=True)
    return ok, len(d) - len(ok)


def _label_provenance(df):
    if "label_source" in df.columns and df["label_source"].notna().any():
        vals = sorted(df["label_source"].dropna().astype(str).unique())
        human = all("human" in v.lower() for v in vals)
        return {"human_verified": human, "label_source": ", ".join(vals)}
    return {"human_verified": False, "label_source": "machine_generated (sentiment backend such as VADER/Azure; not human-verified)"}


def _readiness(counts, task):
    if task == "binary":
        neg = counts.get("negative", 0)
        non = counts.get("positive", 0) + counts.get("neutral", 0)
        sizes = {"negative": neg, "non_negative": non}
    else:
        sizes = {c: counts.get(c, 0) for c in CLASSES3}
    small = {k: v for k, v in sizes.items() if v < MIN_PER_CLASS}
    return {"ready": not small, "class_sizes": sizes,
            "reason": None if not small else
            f"classes below the minimum of {MIN_PER_CLASS} reviews each: {small}"}


def _cv_eval(name, pipe, X, y, labels, binary, n_splits):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    pred = cross_val_predict(pipe, X, y, cv=cv)
    out = {"accuracy": round(float(accuracy_score(y, pred)), 4)}
    if binary:
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=["negative"], zero_division=0)
        out.update(precision_negative=round(float(p[0]), 4), recall_negative=round(float(r[0]), 4),
                   f1_negative=round(float(f[0]), 4))
        proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")
        classes = sorted(set(y))
        out["roc_auc"] = round(float(roc_auc_score((np.array(y) == "negative").astype(int),
                                                   proba[:, classes.index("negative")])), 4)
    else:
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
        out.update(precision_macro=round(float(p), 4), recall_macro=round(float(r), 4), f1_macro=round(float(f), 4))
        _, _, f_each, _ = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        out["f1_per_class"] = {l: round(float(v), 4) for l, v in zip(labels, f_each)}
    out["confusion_matrix"] = confusion_matrix(y, pred, labels=labels).tolist()
    return out


def make_registry(get_dataset):
    """get_dataset() -> (DataFrame with feedback+sentiment, source_name). Returns the tool registry."""
    ctx = {"profile": None}

    def _data():
        df, source = get_dataset()
        clean, dropped = clean_labelled(df)
        return df, clean, dropped, source

    def profile_dataset():
        df, clean, dropped, source = _data()
        counts = clean["sentiment"].value_counts().to_dict()
        prov = _label_provenance(df)
        dups = int(clean["feedback"].str.lower().duplicated().sum())
        prof = {
            "source": source, "rows_total": int(len(df)), "rows_usable": int(len(clean)),
            "rows_dropped_missing_text_or_label_not_in_3_classes": dropped,
            "class_counts_3way": {c: int(counts.get(c, 0)) for c in CLASSES3},
            "binary_counts": {"negative": int(counts.get("negative", 0)),
                              "non_negative": int(counts.get("positive", 0) + counts.get("neutral", 0))},
            "duplicate_texts": dups,
            "avg_words": round(float(clean["feedback"].str.split().str.len().mean()), 1) if len(clean) else 0,
            "label_provenance": prov,
            "binary_training": _readiness(counts, "binary"),
            "multiclass_training": _readiness(counts, "multiclass"),
            "warnings": ([f"{dups} duplicate review texts can inflate cross-validation scores"] if dups else []) +
                        ([] if prov["human_verified"] else
                         ["Labels are machine-generated: models learn to imitate that labeller, not to find the truth"]),
        }
        ctx["profile"] = {"source": source, "rows": int(len(clean))}
        return prof

    def _train(task):
        if ctx["profile"] is None:
            return {"error": "Refused: run profile_dataset first (profiling is required before training)."}
        df, clean, dropped, source = _data()
        if source != ctx["profile"]["source"] or len(clean) != ctx["profile"]["rows"]:
            ctx["profile"] = None
            return {"error": "Refused: the dataset changed since profiling. Run profile_dataset again."}
        counts = clean["sentiment"].value_counts().to_dict()
        ready = _readiness(counts, task)
        if not ready["ready"]:
            return {"status": "deferred", "trained": False, "task": task,
                    "message": f"Training deferred: {ready['reason']}. Add more labelled reviews."}
        binary = task == "binary"
        y = np.where(clean["sentiment"] == "negative", "negative", "non_negative") if binary \
            else clean["sentiment"].to_numpy()
        labels = ["negative", "non_negative"] if binary else CLASSES3
        n_splits = min(5, min(ready["class_sizes"].values()))
        X = clean["feedback"].to_numpy()
        MODEL_DIR.mkdir(exist_ok=True)
        models, files = {}, {}
        for name, pipe in _pipelines().items():
            models[name] = _cv_eval(name, pipe, X, y, labels, binary, n_splits)
            pipe.fit(X, y)  # final model uses all rows; scores above are the cross-validated estimates
            path = MODEL_DIR / f"{task}_{name}.joblib"
            joblib.dump(pipe, path)
            files[name] = path.name
        _, baseline_counts = np.unique(y, return_counts=True)
        record = {
            "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "task": task,
            "source": source, "rows": int(len(clean)), "labels": labels, "cv_splits": n_splits,
            "class_counts": {k: int(v) for k, v in zip(*np.unique(y, return_counts=True))},
            "majority_class_baseline_accuracy": round(float(baseline_counts.max() / len(y)), 4),
            "label_provenance": _label_provenance(df), "models": models, "files": files,
            "note": "Scores are stratified cross-validation estimates on this dataset only.",
        }
        if max(m_["accuracy"] for m_ in models.values()) >= 0.98:
            record["note"] += (" CAUTION: near-perfect scores usually mean an easy or repetitive dataset "
                               "(for example template or duplicate text) or labels that follow simple word rules; "
                               "do not read them as real-world accuracy.")
        m = load_metrics()
        m[task] = record
        _save_metrics(m)
        return {"status": "trained", "trained": True, **record}

    def train_binary_models():
        return _train("binary")

    def train_multiclass_models():
        return _train("multiclass")

    def evaluate_models(task=None):
        m = load_metrics()
        if task in ("binary", "multiclass"):
            m = {task: m[task]} if task in m else {}
        if not m:
            return {"error": "No trained models/metrics yet. Profile the data, then train first."}
        return {"metrics": m}

    def get_model_status():
        m = load_metrics()
        out = {}
        for task in ("binary", "multiclass"):
            rec = m.get(task)
            files_ok = bool(rec) and all((MODEL_DIR / f).exists() for f in rec["files"].values())
            out[task] = ({"trained": True, "usable": files_ok, "trained_at": rec["trained_at"], "rows": rec["rows"],
                          "source": rec["source"], "label_provenance": rec["label_provenance"]}
                         if rec else {"trained": False})
        return out

    def predict_customer_feedback(text, task="both"):
        text = str(text or "").strip()
        if not text or len(text) > 1000:
            return {"error": "text must be 1 to 1000 characters"}
        if task not in ("binary", "multiclass", "both"):
            return {"error": "task must be binary, multiclass or both"}
        m = load_metrics()
        tasks = ["binary", "multiclass"] if task == "both" else [task]
        out, missing = {}, []
        for t in tasks:
            if t not in m:
                missing.append(t)
                continue
            preds, votes, tops = {}, [], []
            for name, fname in m[t]["files"].items():
                path = MODEL_DIR / fname
                if not path.exists():
                    return {"error": f"model file {fname} is missing; retrain {t}"}
                pipe = joblib.load(path)
                known = set(pipe.named_steps["tfidf"].vocabulary_)
                words = set(pipe.named_steps["tfidf"].build_analyzer()(text))
                proba = pipe.predict_proba([text])[0]
                classes = [str(c) for c in pipe.classes_]
                label = classes[int(np.argmax(proba))]
                preds[name] = {"label": label, "probabilities": {c: round(float(p), 3) for c, p in zip(classes, proba)},
                               "known_terms": len(words & known)}
                votes.append(label)
                tops.append(float(np.max(proba)))
            reasons = []
            if len(set(votes)) > 1:
                reasons.append("the two models disagree")
            if min(tops) < UNCERTAIN_BELOW:
                reasons.append(f"top probability below {UNCERTAIN_BELOW}")
            if all(p["known_terms"] == 0 for p in preds.values()):
                reasons.append("no words in the review were seen in training")
            out[t] = {"models": preds, "uncertain": bool(reasons),
                      "uncertainty_reasons": reasons or ["none"],
                      "label_provenance": m[t]["label_provenance"]["label_source"]}
        res = {"predictions": out}
        if missing:
            res["not_available"] = f"No trained {', '.join(missing)} model. Train it first."
        if not out:
            return {"error": res["not_available"]}
        return res

    P = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
    task_p = {"task": {"type": "string", "enum": ["binary", "multiclass"], "description": "Optional filter"}}
    tools = [
        Tool("profile_dataset", "Profile the labelled dataset: class counts, provenance, training readiness. Must run before training.", P({}), profile_dataset),
        Tool("train_binary_models", "Train negative vs non-negative models (TF-IDF + Logistic Regression and Random Forest).", P({}), train_binary_models),
        Tool("train_multiclass_models", "Train positive/neutral/negative models (TF-IDF + Logistic Regression and Random Forest).", P({}), train_multiclass_models),
        Tool("evaluate_models", "Return stored cross-validated metrics (accuracy, precision, recall, F1, confusion matrix, ROC-AUC for binary).", P(task_p), evaluate_models),
        Tool("predict_customer_feedback", "Predict sentiment for a new review with the trained models; returns probabilities and uncertainty.",
             P({"text": {"type": "string"}, "task": {"type": "string", "enum": ["binary", "multiclass", "both"]}}, ["text"]), predict_customer_feedback),
        Tool("get_model_status", "Which models are trained, when, on what data and label source.", P({}), get_model_status),
    ]
    return {t.name: t for t in tools}


def _fmt_metrics(rec):
    lines = [f"{rec['task'].title()} ({rec['rows']} rows, {rec['cv_splits']}-fold stratified CV, "
             f"majority-class baseline accuracy {rec['majority_class_baseline_accuracy']}):"]
    for name, m in rec["models"].items():
        keys = [k for k in m if k not in ("confusion_matrix", "f1_per_class")]
        lines.append(f"  {name}: " + ", ".join(f"{k}={m[k]}" for k in keys))
        lines.append(f"    confusion matrix (rows=true, cols=predicted, order {rec['labels']}): {m['confusion_matrix']}")
    return "\n".join(lines)


def make_planner():
    """Rule-based fallback planner; it executes the same tools in rounds and formats real results."""
    import re

    def planner(message, history, call):
        m = message.lower()
        out, rnd = [], 1
        want_bin = bool(re.search(r"binary|non-negative|negative vs", m))
        want_multi = bool(re.search(r"multi|three|3-class|3 class|neutral", m)) and "train" in m
        if "train" in m or "build model" in m:
            prof = call("profile_dataset", {}, rnd); rnd += 1
            out.append(f"Profile: {prof['rows_usable']} usable rows from {prof['source']}; classes {prof['class_counts_3way']}; "
                       f"labels: {prof['label_provenance']['label_source']}.")
            tasks = [t for t, f in (("binary", want_bin or not want_multi), ("multiclass", want_multi or not want_bin)) if f]
            for t in tasks:
                res = call("train_binary_models" if t == "binary" else "train_multiclass_models", {}, rnd)
                if res.get("error"):
                    out.append(f"{t}: {res['error']}")
                elif res.get("status") == "deferred":
                    out.append(f"{t}: {res['message']}")
                else:
                    out.append(f"{t}: trained and saved ({', '.join(res['files'].values())}).")
            rnd += 1
            ev = call("evaluate_models", {}, rnd)
            if "metrics" in ev:
                out += [_fmt_metrics(r) for r in ev["metrics"].values()]
            out.append("Reminder: scores are cross-validated estimates on machine-generated labels, not proof of real-world accuracy.")
            if "metrics" in ev:
                out += [r["note"] for r in ev["metrics"].values() if "CAUTION" in r["note"]][:1]
        elif "profile" in m:
            p = call("profile_dataset", {}, 1)
            out.append(json.dumps(p, indent=1))
        elif re.search(r"evaluat|metric|accuracy|compare|f1|confusion", m):
            ev = call("evaluate_models", {}, 1)
            out.append(ev["error"] if "error" in ev else "\n".join(_fmt_metrics(r) for r in ev["metrics"].values()))
        elif re.search(r"predict|classify", m):
            quoted = re.search(r"[\"“'](.+?)[\"”']", message) or re.search(r"(?:predict|classify)[^:]*:\s*(.+)", message, re.I)
            text = quoted.group(1).strip() if quoted else ""
            st = call("get_model_status", {}, 1)
            res = call("predict_customer_feedback", {"text": text}, 2)
            if "error" in res:
                out.append(res["error"])
            else:
                for t, r in res["predictions"].items():
                    out.append(f"{t}: " + "; ".join(f"{n}: {p['label']} {p['probabilities']}" for n, p in r["models"].items()))
                    out.append(f"  uncertain: {r['uncertain']} ({'; '.join(r['uncertainty_reasons'])}); labels are {r['label_provenance']}")
                if res.get("not_available"):
                    out.append(res["not_available"])
        elif "status" in m or "trained" in m:
            out.append(json.dumps(call("get_model_status", {}, 1), indent=1))
        else:
            out.append("I can: profile the dataset, train binary/multiclass models, evaluate, predict a review "
                       "(e.g. predict: \"battery died in two days\"), or show model status.")
        return "\n".join(out)
    return planner
