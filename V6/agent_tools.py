"""Deterministic business-analysis tools. All metrics are calculated in Python."""
import re
from collections import Counter


def calculate_average(rows, field="negative_rate"):
    """Calculate average of a supported numeric product metric."""
    products = rows if isinstance(rows, list) else []
    allowed = {"negative_rate", "net_sentiment", "reviews"}
    if field not in allowed:
        return {"error": f"field must be one of {sorted(allowed)}"}
    values = [float(p[field]) for p in products if field in p]
    return {"field": field, "average": round(sum(values) / len(values), 2) if values else None,
            "products_in_calculation": len(values)}


def get_business_kpis(kpis):
    return {k: kpis.get(k) for k in ["total_reviews", "sentiment_counts", "sentiment_pct",
            "net_sentiment_score", "highest_risk_product", "complaint_categories", "backend"]}


def get_product_performance(kpis, product=""):
    items = kpis.get("by_product", [])
    if product:
        items = [x for x in items if product.casefold() in x["product"].casefold()]
    return {"products": items, "count": len(items)}


def get_complaint_analysis(kpis):
    return {"complaint_categories": kpis.get("complaint_categories", []),
            "note": "Categories are keyword-based indicators, not verified root causes."}


def search_customer_feedback(rows, query, product="", limit=8):
    terms = [t for t in re.findall(r"[a-z0-9]+", query.lower()) if len(t) > 2]
    found = []
    for _, row in rows.iterrows():
        text = str(row.get("feedback", ""))
        prod = str(row.get("product", ""))
        if product and product.casefold() not in prod.casefold():
            continue
        score = sum(1 for t in terms if t in text.lower() or t in prod.lower())
        if score:
            found.append({"product": prod, "sentiment": str(row.get("sentiment", "unknown")),
                          "feedback": text[:450], "match_terms": score})
    found.sort(key=lambda x: -x["match_terms"])
    return {"matches": found[:max(1, min(int(limit), 10))], "total_matches": len(found)}
