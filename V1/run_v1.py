"""Run V1: Azure sentiment + shared KPIs on the sample CSV."""
import json
import sys
from pathlib import Path

import azure_backend
from kpis import compute_kpis, load_feedback

BASE_DIR = Path(__file__).resolve().parent


def main():
    df = load_feedback(BASE_DIR / "data" / "sample_feedback.csv")
    try:
        result = azure_backend.analyze(df)
    except azure_backend.BackendUnavailable as exc:
        print("Azure backend unavailable:", exc)
        sys.exit(1)

    out_dir = BASE_DIR / "output"
    out_dir.mkdir(exist_ok=True)
    result.to_csv(out_dir / "results_v1.csv", index=False)

    kpis = compute_kpis(result)
    print("Backend used:", kpis["backend"])
    print(json.dumps(kpis, indent=2))


if __name__ == "__main__":
    main()
