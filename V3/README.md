# Customer Feedback Intelligence - V3

Flask + pandas + Chart.js dashboard for customer reviews (CSV: `customer_id, product, feedback`).

## Architecture (hybrid)
| Layer | Primary | Fallback |
|---|---|---|
| Sentiment + key phrases | Azure AI Language (needs active subscription) | VADER + YAKE (local) |
| Executive report | Gemini API or Ollama (optional) | Template report (clearly labelled, no AI) |

* KPIs (counts, %, net sentiment, product analytics, complaint categories) are always calculated in
  Python (`kpis.py`) and are identical for every backend.
* The LLM receives only aggregated KPIs and key-phrase fragments (no customer IDs) and must not calculate numbers.
* The dashboard always shows which backend produced the sentiment and the report.

## Run (Windows PowerShell)
```
cd V3
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then edit .env (optional keys). Never commit .env
python app.py
```
Open http://127.0.0.1:8000 . With no keys, VADER + the template report are used.

## Files
`app.py` routes and CSV download | `backends.py` backend router | `azure_backend.py` | `vader_backend.py` |
`kpis.py` CSV validation + KPIs | `report.py` template report | `llm_report.py` Gemini/Ollama report |
`templates/dashboard.html` Bootstrap-free dashboard with Chart.js | `data/` sample CSVs

## Limitations
* VADER is a word list for short English text. On the 20-row sample it labels "The battery drains very quickly"
  as neutral, "Good performance but expensive" as positive and "Average product, nothing special" as negative.
  It has no "mixed" label and misses sarcasm and negation in some cases.
* Azure AI Language gives model estimates, not ground truth. Azure was not available at final testing because the
  free credit had expired, so VADER was the backend used.
* Complaint categories are rule-based keyword matches (a review can match several, wording outside the list is missed).
* DistilBERT SST-2 (not included) would be English binary only (positive/negative), no neutral class.
* Small samples (12-20 reviews) make percentages unstable. LLM wording is not verified against the raw reviews.
* One shared result in memory: suitable for a single-user classroom demo only.

## Safeguards (final checks)
* CSV headers are matched ignoring case and spaces (`Customer_ID` is accepted).
* Any Azure SDK error (timeout, bad response, rejected key) falls back to VADER in Auto mode and is shown as a notice.
* LLM report guard: if the model writes a number that is not in the Python-calculated KPIs (1-3 allowed for lists),
  the answer is rejected and the labelled template report is shown instead. This reduces invented figures but does not
  prove the wording is correct.
* Charts load Chart.js from a CDN, so the browser needs internet access for the charts.
