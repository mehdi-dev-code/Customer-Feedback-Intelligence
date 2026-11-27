"""V4 OpenAI chatbot grounded in the currently analysed feedback dataset."""
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent / ".env")

class ChatUnavailable(Exception):
    pass

def answer_question(question, history, kpis, rows):
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or "your-" in api_key.lower():
        raise ChatUnavailable("OPENAI_API_KEY is missing. Add it to .env and restart the app.")

    # Send aggregate KPIs plus a bounded set of anonymised review excerpts.
    review_lines = []
    if rows is not None:
        for row in rows.head(30).itertuples(index=False):
            review_lines.append({
                "product": str(getattr(row, "product", ""))[:100],
                "feedback": str(getattr(row, "feedback", ""))[:500],
                "sentiment": str(getattr(row, "sentiment", "")),
                "key_phrases": str(getattr(row, "key_phrases", ""))[:200],
            })

    context = {"calculated_kpis": kpis, "review_examples_max_30": review_lines}
    system = (
        "You are the Customer Feedback Intelligence assistant. Answer only from the supplied "
        "dataset context. The KPI numbers were calculated by Python; do not recalculate or "
        "invent metrics. If the context does not contain enough evidence, say so. Distinguish "
        "observed review evidence from possible explanations and recommendations. Do not reveal "
        "customer IDs or personal data. Mention that sentiment labels and keyword complaint "
        "categories can be imperfect when relevant. Keep answers concise and business-focused.\n\n"
        "CURRENT DATASET CONTEXT (JSON):\n" + __import__("json").dumps(context, ensure_ascii=False, default=str)
    )
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
    messages = [{"role": "system", "content": system}]
    for item in history[-4:]:
        if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
            messages.append({"role": item["role"], "content": item["content"][:800]})
    messages.append({"role": "user", "content": question[:2000]})
    try:
        client = OpenAI(api_key=api_key, timeout=35.0, max_retries=1)
        response = client.chat.completions.create(
            model=model, messages=messages, temperature=0.2, max_tokens=650
        )
        text = response.choices[0].message.content
        if not text:
            raise ChatUnavailable("The model returned an empty answer. Please try again.")
        return text.strip(), model
    except ChatUnavailable:
        raise
    except Exception as exc:
        # Do not expose SDK request details or secrets in the browser.
        code = getattr(exc, "status_code", None)
        if code == 401:
            raise ChatUnavailable("OpenAI authentication failed. Check the key in .env.") from None
        if code == 429:
            raise ChatUnavailable("OpenAI rate limit or quota reached. Check your API billing/limits.") from None
        raise ChatUnavailable("OpenAI request failed. Check your internet connection, model name and API project limits.") from None


# ---- No-key fallback (added in the updated version) ------------------------------------------
import re as _re


def fallback_answer(question, kpis, rows):
    """Rule-based answer built directly from the calculated KPIs (no AI model, no API key)."""
    q = question.lower()
    prods = kpis.get("by_product", [])
    prod = next((p for p in prods if p["product"].lower() in q), None)
    if prod:
        return (f"{prod['product']}: {prod['reviews']} reviews, {prod['positive']} positive, {prod['neutral']} neutral, "
                f"{prod['negative']} negative (negative rate {prod['negative_rate']}%, net sentiment {prod['net_sentiment']}).")
    if _re.search(r"worst|risk|most negative|attention|problem product", q):
        return f"The highest-risk product is {kpis.get('highest_risk_product')} (highest negative rate with at least 2 reviews)."
    if _re.search(r"best|most positive|top product", q) and prods:
        best = max(prods, key=lambda p: (p["net_sentiment"], p["reviews"]))
        return f"The best net sentiment is {best['product']} ({best['net_sentiment']})."
    if _re.search(r"complain|issue|problem|categor", q):
        cats = kpis.get("complaint_categories", [])[:3]
        return ("Top complaint categories (keyword-based): " + ", ".join(f"{c['category']} ({c['count']})" for c in cats)) if cats else "No complaints were found."
    if _re.search(r"phrase|keyword|topic|mention", q):
        return "Most frequent key phrases: " + ", ".join(p["phrase"] for p in kpis.get("top_key_phrases", [])[:6])
    if _re.search(r"how many|total|count|number", q):
        return f"{kpis['total_reviews']} reviews were analysed: {kpis['sentiment_counts']}."
    if _re.search(r"positive|negative|neutral|percent|%|satisf|sentiment", q):
        return f"Sentiment split: {kpis['sentiment_pct']} (net sentiment {kpis['net_sentiment_score']})."
    return ("I can answer without an AI model about totals, sentiment %, products, complaint categories and key phrases. "
            "Try 'Which product needs attention?'")
