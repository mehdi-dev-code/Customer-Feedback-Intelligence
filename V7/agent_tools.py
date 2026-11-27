"""V6: tools for the AI Business Analyst agent. Numbers always come from Python."""
import re

from agent_core import Tool
from kpis import COMPLAINT_RULES, categorise

SYSTEM = (
    "You are an autonomous AI Business Analyst for customer feedback. You MUST use the tools to get "
    "any number, product fact or review evidence; never invent or estimate figures. You may call "
    "several tools, and call more tools after seeing results. Combine structured analytics "
    "(get_business_kpis, get_product_performance, get_complaint_analysis) with retrieved reviews "
    "(search_customer_feedback). Give recommendations that each cite the complaint category and the "
    "review sources like [R3] that support them. If the tools return no evidence, say so. "
    "Use the conversation history to resolve words like 'it' or 'that product'."
)

# Suggested actions per complaint category. These are generic templates, not findings.
RECS = {
    "Delivery": "review courier performance and delivery-time promises",
    "Battery": "investigate battery performance and update the battery-life claims",
    "Product quality": "run a quality inspection and review returns for defect patterns",
    "Customer support": "improve support response time and first-contact resolution",
    "Price / value": "review pricing against the value customers perceive",
    "Software / app": "prioritise bug fixes for the app or software issues",
    "Connectivity": "test pairing/connection stability across devices",
}


def make_registry(get_kpis, get_rows, get_engine):
    def _product(product):
        names = [p["product"] for p in get_kpis()["by_product"]]
        if product is None or product == "":
            return None, None
        for n in names:
            if n.lower() == str(product).lower():
                return n, None
        return None, {"error": f"unknown product '{product}'", "available_products": names}

    def calculate_average(numbers):
        if not isinstance(numbers, list) or not numbers:
            return {"error": "numbers must be a non-empty list"}
        try:
            vals = [float(x) for x in numbers]
        except (TypeError, ValueError):
            return {"error": "all items must be numbers"}
        return {"count": len(vals), "average": round(sum(vals) / len(vals), 2)}

    def get_business_kpis():
        k = get_kpis()
        return {"sentiment_backend": k["backend"], "total_reviews": k["total_reviews"],
                "sentiment_counts": k["sentiment_counts"], "sentiment_pct": k["sentiment_pct"],
                "net_sentiment_score": k["net_sentiment_score"],
                "highest_risk_product": k["highest_risk_product"],
                "top_key_phrases": [p["phrase"] for p in k["top_key_phrases"][:6]]}

    def get_product_performance(product=None):
        name, err = _product(product)
        if err:
            return err
        rows = get_kpis()["by_product"]
        return {"products": [r for r in rows if name is None or r["product"] == name]}

    def get_complaint_analysis(product=None):
        name, err = _product(product)
        if err:
            return err
        df = get_rows()
        df = df[df["sentiment"].isin(["negative", "mixed"])]
        if name:
            df = df[df["product"] == name]
        counts = {}
        for text in df["feedback"]:
            for c in categorise(text):
                counts[c] = counts.get(c, 0) + 1
        cats = [{"category": k, "count": v} for k, v in sorted(counts.items(), key=lambda t: -t[1])]
        return {"product": name or "all", "negative_or_mixed_reviews": int(len(df)), "categories": cats}

    def search_customer_feedback(query, product=None, top_k=5, min_similarity=0.15):
        name, err = _product(product)
        if err:
            return err
        if not str(query).strip():
            return {"error": "query is empty"}
        engine = get_engine()
        hits = engine.search(str(query), int(top_k), float(min_similarity), name)
        return {"retriever": engine.embedder.split(" (")[0], "count": len(hits),
                "reviews": [{"source": h["source"], "product": h["product"],
                             "sentiment": h["sentiment"], "score": h["score"], "text": h["text"]}
                            for h in hits]}

    P = lambda props, req=(): {"type": "object", "properties": props, "required": list(req)}
    prod = {"type": "string", "description": "Optional product name to filter by"}
    tools = [
        Tool("calculate_average", "Average of a list of numbers.",
             P({"numbers": {"type": "array", "items": {"type": "number"}}}, ["numbers"]), calculate_average),
        Tool("get_business_kpis", "Overall KPIs: review counts, sentiment %, net sentiment, riskiest product.",
             P({}), get_business_kpis),
        Tool("get_product_performance", "Sentiment counts, negative rate and net sentiment per product.",
             P({"product": prod}), get_product_performance),
        Tool("get_complaint_analysis", "Complaint categories from negative/mixed reviews, optionally per product.",
             P({"product": prod}), get_complaint_analysis),
        Tool("search_customer_feedback", "Semantic search over review text; returns reviews with similarity scores.",
             P({"query": {"type": "string"}, "product": prod,
                "top_k": {"type": "integer"}, "min_similarity": {"type": "number"}}, ["query"]),
             search_customer_feedback),
    ]
    return {t.name: t for t in tools}


def _find_product(text, names):
    t = text.lower()
    return next((n for n in names if n.lower() in t), None)


def make_planner(get_kpis):
    """Deterministic planner: runs several tools over several rounds, then composes the answer."""
    def planner(message, history, call):
        names = [p["product"] for p in get_kpis()["by_product"]]
        m = message.lower()
        product = _find_product(message, names)
        if product is None and re.search(r"\b(it|its|that product|this product|that one|they|their)\b", m):
            for h in reversed(history):  # conversation context from earlier turns
                product = _find_product(h["content"], names)
                if product:
                    break
        out = []
        # Round 1: structured analytics
        kpis = call("get_business_kpis", {}, 1)
        perf = call("get_product_performance", {"product": product} if product else {}, 1)
        if re.search(r"\baverage|mean\b", m):
            vals = [p["negative_rate"] for p in perf.get("products", [])]
            avg = call("calculate_average", {"numbers": vals}, 1)
            out.append(f"Average negative rate across {avg.get('count')} product(s): {avg.get('average')}%.")
        target = product or kpis.get("highest_risk_product")
        rows = {p["product"]: p for p in perf.get("products", [])}
        if not product and target:  # perf was for all products
            pass
        # Round 2: complaints for the target product
        comp = call("get_complaint_analysis", {"product": target} if target else {}, 2)
        cats = comp.get("categories", [])
        # Round 3: retrieve evidence for the top complaint category (its own keywords as the query)
        top = cats[0]["category"] if cats else None
        if top in COMPLAINT_RULES:
            query = " ".join(COMPLAINT_RULES[top][:4])
        else:
            query = "problem poor disappointed not working"
        ev = call("search_customer_feedback", {"query": query, "product": target, "top_k": 4,
                                               "min_similarity": 0.05}, 3)
        reviews = [r for r in ev.get("reviews", []) if r["sentiment"] in ("negative", "mixed")]

        head = (f"Overall: {kpis['total_reviews']} reviews, net sentiment {kpis['net_sentiment_score']} "
                f"({kpis['sentiment_pct']['positive']}% positive, {kpis['sentiment_pct']['negative']}% negative).")
        out.insert(0, head)
        if target and target in [p["product"] for p in perf.get("products", [])]:
            p = next(p for p in perf["products"] if p["product"] == target)
            out.append(f"{target}: {p['reviews']} reviews, negative rate {p['negative_rate']}%, "
                       f"net sentiment {p['net_sentiment']}" + (" (highest-risk product)." if not product else "."))
        if cats:
            out.append("Complaint categories for " + str(target) + ": " +
                       ", ".join(f"{c['category']} ({c['count']})" for c in cats[:4]) + ".")
        if reviews:
            out.append("Supporting reviews:\n" + "\n".join(f"  [{r['source']}] ({r['sentiment']}, score {r['score']}) {r['text']}" for r in reviews))
        recs = []
        for c in cats[:3]:
            action = RECS.get(c["category"])
            src = [r["source"] for r in reviews if c["category"] in categorise(r["text"])]
            if action:
                recs.append(f"- Based on '{c['category']}' ({c['count']} complaint(s)"
                            + (f"; evidence: {', '.join(src[:3])}" if src else "; no retrieved review matched, so treat as weak evidence")
                            + f"): {action}.")
        if recs:
            out.append("Recommendations (generic actions linked to the complaint categories above):\n" + "\n".join(recs))
        elif not cats:
            out.append("No complaints were found for this selection, so no recommendations are made.")
        return "\n".join(out)
    return planner
