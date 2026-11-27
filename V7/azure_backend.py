"""V1 backend: Azure AI Language (cloud). Returns the standard columns."""
import os
from pathlib import Path

import pandas as pd
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import (
    AzureError,
    ClientAuthenticationError,
    HttpResponseError,
    ServiceRequestError,
)
from dotenv import load_dotenv

from kpis import STANDARD_COLUMNS

BACKEND_LABEL = "Azure AI Language (cloud)"
BATCH_SIZE = 10   # Azure accepts up to 10 documents per request
MAX_CHARS = 5000  # Azure limit is 5,120 characters per document


class BackendUnavailable(Exception):
    """Azure cannot be used, so the app can fall back to another backend."""


def _client():
    load_dotenv(Path(__file__).resolve().parent / ".env")
    endpoint = os.getenv("AZURE_LANGUAGE_ENDPOINT", "").strip()
    key = os.getenv("AZURE_LANGUAGE_KEY", "").strip()
    if not endpoint or not key or "your-" in endpoint or "your-key" in key:
        raise BackendUnavailable("Azure settings are missing in .env")
    return TextAnalyticsClient(endpoint=endpoint, credential=AzureKeyCredential(key))


def analyze(df):
    client = _client()
    texts = [t[:MAX_CHARS] for t in df["feedback"].astype(str)]
    rows = []
    try:
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            sentiments = client.analyze_sentiment(batch, language="en")
            phrases = client.extract_key_phrases(batch, language="en")
            for offset, (s, p) in enumerate(zip(sentiments, phrases)):
                row = df.iloc[start + offset]
                rec = {
                    "customer_id": row["customer_id"],
                    "product": row["product"],
                    "feedback": row["feedback"],
                    "backend": BACKEND_LABEL,
                }
                if s.is_error:
                    rec.update(sentiment="error", positive=None, neutral=None, negative=None)
                else:
                    sc = s.confidence_scores
                    rec.update(
                        sentiment=s.sentiment,
                        positive=round(sc.positive, 2),
                        neutral=round(sc.neutral, 2),
                        negative=round(sc.negative, 2),
                    )
                rec["key_phrases"] = "" if p.is_error else "; ".join(p.key_phrases)
                rows.append(rec)
    except ClientAuthenticationError:
        raise BackendUnavailable("Azure rejected the key or endpoint") from None
    except HttpResponseError as exc:
        raise BackendUnavailable(f"Azure returned HTTP {exc.status_code}") from None
    except ServiceRequestError:
        raise BackendUnavailable("Could not reach Azure") from None
    except AzureError:
        # timeouts, malformed responses and other SDK errors: fall back instead of a 500 page
        raise BackendUnavailable("Azure request failed") from None
    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)
