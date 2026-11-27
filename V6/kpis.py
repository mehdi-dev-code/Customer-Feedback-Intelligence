"""Shared business KPIs. Same logic for every backend (V1 Azure, V2, V3).
A backend only has to return the STANDARD_COLUMNS below."""
import re
from collections import Counter

import pandas as pd

REQUIRED_COLUMNS = ["customer_id", "product", "feedback"]
STANDARD_COLUMNS = REQUIRED_COLUMNS + [
    "sentiment", "positive", "neutral", "negative", "key_phrases", "backend",
]
SENTIMENTS = ["positive", "neutral", "negative", "mixed"]

# Rule-based complaint categories (keyword matching, see limitations in the report)
COMPLAINT_RULES = {
    "Delivery": ["delivery", "shipping", "shipped", "arrived", "late", "courier", "package", "box"],
    "Battery": ["battery", "charge", "charging"],
    "Product quality": ["broke", "broken", "cracked", "stopped working", "defect",
                        "faulty", "damaged", "cheap", "poor quality"],
    "Customer support": ["support", "service", "staff", "reply", "refund", "agent"],
    "Price / value": ["price", "expensive", "overpriced", "value", "cost"],
    "Software / app": ["app", "crash", "crashes", "crashing", "bug", "software", "update"],
    "Connectivity": ["connection", "bluetooth", "pairing", "disconnect", "drops", "wifi"],
}
_PATTERNS = {
    cat: re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")\b", re.IGNORECASE)
    for cat, words in COMPLAINT_RULES.items()
}


def load_feedback(path):
    """Read the CSV and enforce the schema: customer_id, product, feedback."""
    df = pd.read_csv(path)
    # Accept "Customer_ID", " product " etc.: ignore case and surrounding spaces
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    df = df[REQUIRED_COLUMNS].copy()
    df["customer_id"] = df["customer_id"].astype(str)
    df["product"] = df["product"].fillna("Unknown").astype(str).str.strip()
    df["feedback"] = df["feedback"].fillna("").astype(str).str.strip()
    return df[df["feedback"] != ""].reset_index(drop=True)


def categorise(text):
    found = [cat for cat, pat in _PATTERNS.items() if pat.search(text)]
    return found or ["Other / uncategorised"]


def compute_kpis(df):
    ok = df[df["sentiment"].isin(SENTIMENTS)].copy()
    failed_rows = len(df) - len(ok)
    total = len(ok)
    if total == 0:
        raise ValueError("No rows were analysed successfully")

    counts = {s: int((ok["sentiment"] == s).sum()) for s in SENTIMENTS}
    pct = {s: round(counts[s] * 100 / total, 1) for s in SENTIMENTS}
    net = round((counts["positive"] - counts["negative"]) * 100 / total, 1)

    by_product = []
    for product, g in ok.groupby("product"):
        n = len(g)
        c = {s: int((g["sentiment"] == s).sum()) for s in SENTIMENTS}
        by_product.append({
            "product": product,
            "reviews": n,
            **c,
            "negative_rate": round(c["negative"] * 100 / n, 1),
            "net_sentiment": round((c["positive"] - c["negative"]) * 100 / n, 1),
        })
    by_product.sort(key=lambda r: (-r["negative_rate"], -r["reviews"], r["product"]))

    # Complaint categories use negative and mixed reviews only
    problem = ok[ok["sentiment"].isin(["negative", "mixed"])]
    cat_counter = Counter()
    for text in problem["feedback"]:
        cat_counter.update(categorise(text))
    complaint_categories = [{"category": k, "count": v} for k, v in cat_counter.most_common()]

    phrase_counter = Counter()
    for cell in ok["key_phrases"].fillna(""):
        for p in str(cell).split(";"):
            p = p.strip().lower()
            if p:
                phrase_counter[p] += 1
    top_key_phrases = [{"phrase": k, "count": v} for k, v in phrase_counter.most_common(10)]

    candidates = [r for r in by_product if r["reviews"] >= 2]
    highest_risk_product = candidates[0]["product"] if candidates else None

    return {
        "backend": str(ok["backend"].iloc[0]),
        "total_reviews": total,
        "failed_rows": failed_rows,
        "sentiment_counts": counts,
        "sentiment_pct": pct,
        "net_sentiment_score": net,
        "by_product": by_product,
        "complaint_categories": complaint_categories,
        "top_key_phrases": top_key_phrases,
        "highest_risk_product": highest_risk_product,
    }
