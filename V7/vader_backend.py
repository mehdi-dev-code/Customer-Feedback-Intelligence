"""V2 backend: VADER sentiment (local, low-spec) + YAKE key phrases.
Returns the same standard columns as the Azure backend.

Notes:
- VADER is a word-list (lexicon) method for short English text.
- Label rule (standard VADER cut-offs): compound >= 0.05 positive,
  <= -0.05 negative, otherwise neutral. VADER has no 'mixed' label.
- The positive/neutral/negative columns are VADER's word proportions,
  not probabilities, so they are not comparable with Azure's scores."""
import pandas as pd
import yake
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from kpis import STANDARD_COLUMNS

BACKEND_LABEL = "VADER (local, lexicon-based) + YAKE key phrases"
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def _label(compound):
    if compound >= POS_THRESHOLD:
        return "positive"
    if compound <= NEG_THRESHOLD:
        return "negative"
    return "neutral"


def analyze(df):
    analyzer = SentimentIntensityAnalyzer()
    extractor = yake.KeywordExtractor(lan="en", n=2, top=5)
    rows = []
    for _, row in df.iterrows():
        text = str(row["feedback"])
        scores = analyzer.polarity_scores(text)
        try:
            phrases = [p for p, _score in extractor.extract_keywords(text)]
        except Exception:
            phrases = []
        rows.append({
            "customer_id": row["customer_id"],
            "product": row["product"],
            "feedback": row["feedback"],
            "sentiment": _label(scores["compound"]),
            "positive": round(scores["pos"], 2),
            "neutral": round(scores["neu"], 2),
            "negative": round(scores["neg"], 2),
            "key_phrases": "; ".join(phrases),
            "backend": BACKEND_LABEL,
        })
    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)
