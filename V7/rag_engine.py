"""V5: Retrieval-Augmented Generation over the uploaded reviews.

Pipeline: clean text -> embeddings -> L2-normalise -> FAISS IndexFlatIP (inner product = cosine)
-> Top-K search with a similarity threshold and optional product filter -> grounded answer.

Embedding model: sentence-transformers all-MiniLM-L6-v2 (384 dimensions) when it can be loaded.
If it cannot (not installed / no internet to download it), a TF-IDF vector fallback is used and
the page LABELS it, because TF-IDF matches words, not meaning.
"""
import json
import re

import numpy as np

import llm_client
from llm_report import LLMUnavailable

MODEL_NAME = "all-MiniLM-L6-v2"
_model_cache = {"tried": False, "model": None, "error": None}


def clean_text(text):
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text


def _load_minilm():
    if not _model_cache["tried"]:
        _model_cache["tried"] = True
        try:
            from sentence_transformers import SentenceTransformer
            _model_cache["model"] = SentenceTransformer(MODEL_NAME)
        except Exception as exc:  # not installed, offline, etc.
            _model_cache["error"] = f"{type(exc).__name__}"
    return _model_cache["model"]


def _normalise(mat):
    mat = np.ascontiguousarray(mat, dtype="float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


class RagEngine:
    def __init__(self, rows, prefer="minilm"):
        """rows: analysed DataFrame (customer_id, product, feedback, sentiment, ...)."""
        self.docs = []
        for i, r in enumerate(rows.itertuples(), start=1):
            text = clean_text(r.feedback)
            if text:
                # Source id is the row number, not the customer id
                self.docs.append({"source": f"R{i}", "product": r.product,
                                  "sentiment": r.sentiment, "text": text})
        if not self.docs:
            raise ValueError("No feedback text to index.")
        texts = [d["text"] for d in self.docs]

        model = _load_minilm() if prefer == "minilm" else None
        if model is not None:
            self.embedder = f"{MODEL_NAME} (sentence-transformers)"
            vecs = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            self._encode = lambda qs: model.encode(qs, convert_to_numpy=True, show_progress_bar=False)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
            vecs = vec.fit_transform(texts).toarray()
            self._encode = lambda qs: vec.transform(qs).toarray()
            reason = _model_cache["error"] or "not requested"
            self.embedder = f"TF-IDF fallback ({MODEL_NAME} unavailable: {reason}; matches words, not meaning)"
        self.vectors = _normalise(vecs)
        self.dim = self.vectors.shape[1]
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.dim)
            self.index.add(self.vectors)
            self.index_type = f"FAISS IndexFlatIP ({self.dim} dims, {len(self.docs)} vectors)"
        except ImportError:
            self.index = None
            self.index_type = "NumPy dot product (faiss-cpu not installed)"

    def search(self, question, top_k=5, threshold=0.2, product=None):
        """Return hits sorted by cosine similarity, after the threshold and product filter."""
        q = _normalise(self._encode([clean_text(question)]))
        n = len(self.docs)  # flat index is tiny, so search all and filter by metadata afterwards
        if self.index is not None:
            scores, ids = self.index.search(q, n)
            pairs = zip(ids[0].tolist(), scores[0].tolist())
        else:
            sims = (self.vectors @ q[0]).tolist()
            pairs = sorted(enumerate(sims), key=lambda t: -t[1])
        hits = []
        for i, s in pairs:
            if i < 0:
                continue
            d = self.docs[i]
            if product and d["product"] != product:
                continue
            if s < threshold:
                continue
            hits.append({**d, "score": round(float(s), 3)})
            if len(hits) >= top_k:
                break
        return hits

    def products(self):
        return sorted({d["product"] for d in self.docs})


SYSTEM = (
    "You answer questions about customer reviews using ONLY the EVIDENCE provided. "
    "Cite sources like [R3] after each claim. If the evidence does not answer the question, say "
    "'The retrieved reviews do not contain enough evidence' and stop. Never invent facts, numbers "
    "or quotes, and do not use outside knowledge."
)


def answer(question, hits, mode="auto"):
    """Return dict(answer, label, notice). Never calls the LLM when there is no evidence."""
    if not hits:
        return {"answer": "The retrieved reviews do not contain enough evidence "
                          "(no review passed the similarity threshold).",
                "label": "No generation: nothing retrieved", "notice": None}
    ev = "\n".join(f"[{h['source']}] ({h['product']}, {h['sentiment']}) {h['text']}" for h in hits)
    prompt = f"EVIDENCE:\n{ev}\n\nQUESTION: {question}"
    notice = None
    if mode != "extractive":
        try:
            text, label = llm_client.chat(SYSTEM, [{"role": "user", "content": prompt}], mode)
            return {"answer": text.strip(), "label": f"{label}, answer limited to retrieved reviews",
                    "notice": None}
        except LLMUnavailable as exc:
            notice = f"AI model not used ({exc}). Extractive answer shown."
    lines = [f"[{h['source']}] {h['text']}" for h in hits]
    return {"answer": "Most relevant reviews found (no AI summary):\n" + "\n".join(lines),
            "label": "Extractive answer: retrieved reviews listed verbatim (no AI model)",
            "notice": notice}


# ---- Step 7: evaluation --------------------------------------------------------------------
def evaluate(engine, cases, top_k=3, threshold=0.2):
    """cases: [{question, expect_any: [substrings in a relevant review], product: optional}].
    expect_any=[] means no review should be relevant (irrelevant-question test)."""
    out = []
    for c in cases:
        hits = engine.search(c["question"], top_k, threshold, c.get("product"))
        exp = [e.lower() for e in c["expect_any"]]
        found = any(any(e in h["text"].lower() for e in exp) for h in hits)
        if not exp:
            verdict = "PASS (nothing retrieved)" if not hits else "FAIL (retrieved for irrelevant question)"
        else:
            verdict = "PASS" if found else "MISS (relevant review not retrieved)"
        out.append({"question": c["question"], "product": c.get("product") or "all",
                    "expected": ", ".join(c["expect_any"]) or "nothing",
                    "retrieved": "; ".join(f"{h['source']} {h['score']}" for h in hits) or "none",
                    "verdict": verdict})
    return out
