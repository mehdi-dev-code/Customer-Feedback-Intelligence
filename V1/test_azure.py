"""V1 test: run Azure AI Language sentiment on the sample CSV.
Prints results only. It never prints the key."""
import os
import sys
from pathlib import Path

import pandas as pd
from azure.ai.textanalytics import TextAnalyticsClient
from azure.core.credentials import AzureKeyCredential
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

ENDPOINT = os.getenv("AZURE_LANGUAGE_ENDPOINT", "").strip()
KEY = os.getenv("AZURE_LANGUAGE_KEY", "").strip()
REQUIRED_COLUMNS = ["customer_id", "product", "feedback"]
BATCH_SIZE = 10  # Azure accepts up to 10 documents per sentiment request


def main():
    if not ENDPOINT or not KEY or "your-" in ENDPOINT or "your-key" in KEY:
        print("Azure settings are missing or still placeholders in V1/.env")
        sys.exit(1)

    df = pd.read_csv(BASE_DIR / "data" / "sample_feedback.csv")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print("CSV is missing columns:", missing)
        sys.exit(1)

    client = TextAnalyticsClient(endpoint=ENDPOINT, credential=AzureKeyCredential(KEY))
    texts = df["feedback"].astype(str).tolist()
    rows = []

    try:
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            results = client.analyze_sentiment(batch, language="en")
            for offset, res in enumerate(results):
                i = start + offset
                base = {
                    "customer_id": df.iloc[i]["customer_id"],
                    "product": df.iloc[i]["product"],
                }
                if res.is_error:
                    rows.append({**base, "sentiment": "error",
                                 "positive": None, "neutral": None, "negative": None})
                else:
                    s = res.confidence_scores
                    rows.append({**base, "sentiment": res.sentiment,
                                 "positive": round(s.positive, 2),
                                 "neutral": round(s.neutral, 2),
                                 "negative": round(s.negative, 2)})
    except Exception as exc:
        print("Azure call failed:", type(exc).__name__)
        print(str(exc).splitlines()[0][:300])
        sys.exit(1)

    out = pd.DataFrame(rows)
    print("Backend used: Azure AI Language (cloud)")
    print(out.to_string(index=False))
    print()
    print(out["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()
