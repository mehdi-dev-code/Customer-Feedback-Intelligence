"""Chat-style LLM access for V4+ (Gemini REST or local Ollama). Same fallback rules as llm_report.py."""
import os

import requests

from llm_report import LLMUnavailable  # reuses env loading and the exception type

TIMEOUT = 45


def _gemini(system, messages):
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    if not key or "your-" in key:
        raise LLMUnavailable("GEMINI_API_KEY is missing in .env")
    contents = [{"role": "model" if m["role"] == "assistant" else "user",
                 "parts": [{"text": m["content"]}]} for m in messages]
    body = {"systemInstruction": {"parts": [{"text": system}]}, "contents": contents,
            "generationConfig": {"temperature": 0.2}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    try:
        r = requests.post(url, headers={"x-goog-api-key": key}, json=body, timeout=TIMEOUT)
    except requests.RequestException:
        raise LLMUnavailable("could not reach the Gemini API") from None
    if r.status_code != 200:
        raise LLMUnavailable(f"Gemini returned HTTP {r.status_code}")
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"], f"Gemini ({model})"
    except (KeyError, IndexError, ValueError):
        raise LLMUnavailable("Gemini returned an unexpected response") from None


def _ollama(system, messages):
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434").strip()
    model = os.getenv("OLLAMA_MODEL", "").strip()
    if not model:
        raise LLMUnavailable("OLLAMA_MODEL is not set in .env")
    body = {"model": model, "stream": False, "options": {"temperature": 0.2},
            "messages": [{"role": "system", "content": system}] + messages}
    try:
        r = requests.post(f"{host}/api/chat", json=body, timeout=120)
    except requests.RequestException:
        raise LLMUnavailable("Ollama is not running") from None
    if r.status_code != 200:
        raise LLMUnavailable(f"Ollama returned HTTP {r.status_code}")
    try:
        return r.json()["message"]["content"], f"Ollama ({model}, local)"
    except (KeyError, ValueError):
        raise LLMUnavailable("Ollama returned an unexpected response") from None


def chat(system, messages, mode="auto"):
    """Return (text, label). Raises LLMUnavailable with the reasons if no model works."""
    order = {"gemini": [_gemini], "ollama": [_ollama]}.get(mode, [_gemini, _ollama])
    reasons = []
    for fn in order:
        try:
            return fn(system, messages)
        except LLMUnavailable as exc:
            reasons.append(str(exc))
    raise LLMUnavailable("; ".join(reasons))
