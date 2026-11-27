"""V4: context-based chatbot. Answers only from the CURRENT dataset's KPIs and a few
relevant (anonymised) reviews. If no LLM is available, a rule-based answerer reads the same KPIs."""
import json
import re

import llm_client
from llm_report import LLMUnavailable

MAX_HISTORY = 10  # messages kept per conversation
STOP = {"the", "a", "an", "is", "are", "of", "and", "to", "in", "for", "what", "which", "how",
        "do", "does", "about", "with", "on", "it", "my", "customers", "customer", "say", "said"}

SYSTEM = (
    "You are a customer-feedback analyst assistant. Answer ONLY from the CONTEXT given in the "
    "latest user message (KPIs calculated by Python and a few sample reviews). Never invent "
    "numbers, products, or quotes. Do not calculate new statistics; quote the ones provided. "
    "If the context does not contain the answer, say so plainly. Keep answers short and mention "
    "which KPI or review type supports the answer."
)


def _tokens(text):
    return {w for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP and len(w) > 2}


def relevant_reviews(question, rows, limit=5):
    """Simple keyword-overlap retrieval; no customer ids are returned."""
    q = _tokens(question)
    scored = []
    for r in rows.itertuples():
        score = len(q & _tokens(f"{r.feedback} {r.product}"))
        if score:
            scored.append((score, r))
    scored.sort(key=lambda t: -t[0])
    return [{"product": r.product, "sentiment": r.sentiment, "feedback": r.feedback}
            for _, r in scored[:limit]]


def _facts(k):
    return {"backend": k["backend"], "total_reviews": k["total_reviews"],
            "sentiment_counts": k["sentiment_counts"], "sentiment_pct": k["sentiment_pct"],
            "net_sentiment_score": k["net_sentiment_score"], "by_product": k["by_product"],
            "complaint_categories": k["complaint_categories"],
            "top_key_phrases": k["top_key_phrases"], "highest_risk_product": k["highest_risk_product"]}


def rule_answer(question, k, rows):
    """No-AI answer built directly from the KPIs."""
    q = question.lower()
    prod = next((p for p in k["by_product"] if p["product"].lower() in q), None)
    if prod:
        return (f"{prod['product']}: {prod['reviews']} reviews, {prod['positive']} positive, "
                f"{prod['neutral']} neutral, {prod['negative']} negative "
                f"(negative rate {prod['negative_rate']}%, net sentiment {prod['net_sentiment']}).")
    if re.search(r"worst|risk|most negative|lowest|problem product", q):
        return f"The highest-risk product is {k['highest_risk_product']} (highest negative rate with at least 2 reviews)."
    if re.search(r"best|most positive|top product|highest", q):
        best = max(k["by_product"], key=lambda p: (p["net_sentiment"], p["reviews"]))
        return f"The best net sentiment is {best['product']} ({best['net_sentiment']})."
    if re.search(r"complain|issue|problem|categor", q):
        c = k["complaint_categories"][:3]
        return "Top complaint categories: " + ", ".join(f"{x['category']} ({x['count']})" for x in c) if c else "No complaints were found."
    if re.search(r"phrase|keyword|topic|mention", q):
        return "Most frequent key phrases: " + ", ".join(p["phrase"] for p in k["top_key_phrases"][:6])
    if re.search(r"how many|total|count|number", q):
        return f"{k['total_reviews']} reviews were analysed: {k['sentiment_counts']}."
    if re.search(r"positive|negative|neutral|percent|%|satisf|sentiment", q):
        return f"Sentiment split: {k['sentiment_pct']} (net sentiment {k['net_sentiment_score']})."
    return ("I can answer from the current dataset about: totals, sentiment %, products, "
            "complaint categories and key phrases. Try 'Which product is riskiest?'")


def ask(question, history, k, rows, mode="auto"):
    """Return dict(answer, label, notice). history is a list of {role, content}."""
    context = {"kpis": _facts(k), "sample_reviews": relevant_reviews(question, rows)}
    prompt = f"CONTEXT:\n{json.dumps(context, indent=1)}\n\nQUESTION: {question}"
    msgs = history[-MAX_HISTORY:] + [{"role": "user", "content": prompt}]
    if mode != "rules":
        try:
            text, label = llm_client.chat(SYSTEM, msgs, mode)
            return {"answer": text.strip(), "label": f"{label}, grounded in current KPIs", "notice": None}
        except LLMUnavailable as exc:
            notice = f"AI model not used ({exc}). Rule-based answer shown."
    else:
        notice = None
    return {"answer": rule_answer(question, k, rows),
            "label": "Rule-based answer from calculated KPIs (no AI model)", "notice": notice}
