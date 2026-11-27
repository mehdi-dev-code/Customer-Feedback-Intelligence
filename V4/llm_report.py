"""V3: optional generative executive report.

Rules:
- The LLM only receives Python-calculated KPIs (no customer IDs, no raw feedback).
- The LLM never calculates numbers; it explains the numbers it is given.
- If no LLM is configured or the call fails, the template report is used
  and labelled as such. The limitations section is always added by Python.
"""
import json
import os
import re
from pathlib import Path

import requests
from dotenv import load_dotenv

from report import build_template_report

load_dotenv(Path(__file__).resolve().parent / ".env")

REPORT_MODES = {
    "auto": "Auto (Gemini, then Ollama, otherwise template)",
    "template": "Template report only (no AI model)",
    "gemini": "Gemini API only",
    "ollama": "Ollama (local) only",
}
TIMEOUT = 40


class LLMUnavailable(Exception):
    """The generative model cannot be used; fall back to the template."""


def _facts(k):
    """Only aggregated numbers are sent to the model."""
    return {
        "total_reviews": k["total_reviews"],
        "sentiment_counts": k["sentiment_counts"],
        "sentiment_pct": k["sentiment_pct"],
        "net_sentiment_score": k["net_sentiment_score"],
        "highest_risk_product": k["highest_risk_product"],
        "by_product": k["by_product"],
        "complaint_categories": k["complaint_categories"],
        "top_key_phrases": k["top_key_phrases"],
        "sentiment_method": k["backend"],
    }


def _prompt(k):
    return (
        "You are a business analyst writing a short executive report for a company.\n"
        "Use ONLY the JSON facts below. Do not calculate or invent any number, "
        "product, or quote. If something is not in the facts, do not mention it.\n"
        "Write in plain English with exactly these sections, each as a line starting "
        "with '## ' followed by 2-4 bullet lines starting with '- ':\n"
        "## Overview\n## Product findings\n## Top complaints\n## Recommendations\n"
        "Every recommendation must name the complaint category or product it is based on.\n\n"
        "FACTS:\n" + json.dumps(_facts(k), indent=2)
    )


def _call_gemini(prompt):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not key or "your-" in key:
        raise LLMUnavailable("GEMINI_API_KEY is missing in .env")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        r = requests.post(url, headers={"x-goog-api-key": key},
                          json={"contents": [{"parts": [{"text": prompt}]}],
                                "generationConfig": {"temperature": 0.2}},
                          timeout=TIMEOUT)
    except requests.RequestException:
        raise LLMUnavailable("could not reach the Gemini API") from None
    if r.status_code != 200:
        raise LLMUnavailable(f"Gemini returned HTTP {r.status_code}")
    try:
        text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, ValueError):
        raise LLMUnavailable("Gemini returned an unexpected response") from None
    return text, f"Gemini ({model})"


def _call_ollama(prompt):
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model:
        raise LLMUnavailable("OLLAMA_MODEL is not set in .env")
    try:
        r = requests.post(f"{host}/api/generate",
                          json={"model": model, "prompt": prompt, "stream": False,
                                "options": {"temperature": 0.2}},
                          timeout=120)
    except requests.RequestException:
        raise LLMUnavailable("Ollama is not running") from None
    if r.status_code != 200:
        raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}")
    try:
        return r.json()["response"], f"Ollama ({model}, local)"
    except (KeyError, ValueError):
        raise LLMUnavailable("Ollama returned an unexpected response") from None


def _numbers_in(obj, out):
    """Collect every number in the facts, with the spellings a model might use."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(f"{obj:g}")
        out.add(f"{float(obj):.1f}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, out)


def _check_numbers(text, k):
    """Guard: reject a model answer that contains a number not present in the KPIs.
    Small integers 1-3 are allowed because models write lists such as 'top 3'."""
    allowed = set()
    _numbers_in(_facts(k), allowed)
    for num in re.findall(r"\d+(?:\.\d+)?", text):
        if num in allowed or num in {"1", "2", "3"}:
            continue
        if f"{float(num):g}" in allowed:
            continue
        raise LLMUnavailable(f"the model wrote the number {num}, which is not in the KPIs")


def _parse(text):
    """Turn '## Title' + '- bullet' text into the dashboard's section format."""
    sections, current = [], None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("## "):
            current = {"title": line[3:].strip(), "items": []}
            sections.append(current)
        elif line[:1] in "-*" and current is not None and len(line) > 2:
            current["items"].append(line[1:].strip().replace("**", ""))
    sections = [s for s in sections if s["items"]]
    if len(sections) < 2:
        raise LLMUnavailable("the model answer was not in the expected format")
    return sections


def build_report(k, mode="auto"):
    """Return (report_dict, notice). notice is None unless a fallback happened."""
    template = build_template_report(k)
    if mode == "template":
        return template, None
    callers = {"gemini": [_call_gemini], "ollama": [_call_ollama],
               "auto": [_call_gemini, _call_ollama]}.get(mode, [_call_gemini, _call_ollama])
    reasons = []
    for call in callers:
        try:
            text, label = call(_prompt(k))
            sections = _parse(text)
            _check_numbers(text, k)
        except LLMUnavailable as exc:
            reasons.append(str(exc))
            continue
        limits = [s for s in template["sections"] if s["title"] == "Limitations"]
        sections += limits
        sections.append({"title": "Note", "items": [
            "Numbers come from Python calculations. The AI model only wrote the "
            "explanations and recommendations, and its wording has not been verified "
            "against the raw reviews."]})
        return {"label": f"Generated by {label} from Python-calculated KPIs",
                "sections": sections}, None
    notice = "AI report not used (" + "; ".join(reasons) + "). Template report shown instead."
    return template, notice
