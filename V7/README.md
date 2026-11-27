# Customer Feedback Intelligence - V7 (final, contains V1-V7 features)

## What it does
| Page | Feature |
|---|---|
| Dashboard | CSV upload, sentiment (Azure AI Language or VADER fallback), key phrases, KPIs, Chart.js charts, results table, CSV download, executive report (Gemini / Ollama / template) |
| Chatbot | Context-based Q&A on the current data, history, clear chat, PowerPoint report |
| RAG Assistant | FAISS retrieval, product filter, similarity threshold, Top-K, grounded answer with sources, evaluation page |
| AI Analyst Agent | OpenAI function calling over 5 tools, multi-round, session history, execution trace |
| Predictive Agent | TF-IDF + Logistic Regression / Random Forest, binary and 3-class, stratified CV, metrics dashboard, predictions with probabilities and uncertainty |

Every page labels which backend actually produced the output. KPIs and metrics are always computed in Python/scikit-learn.

## Run (Windows PowerShell)
```
cd V7
py -3 -m venv .venv          # Python 3.11 or newer
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env     # edit only if you have keys; never share or commit .env
python app.py
```
Open http://127.0.0.1:8000. With no keys everything still runs (VADER, template/rule-based answers, TF-IDF retrieval).
Optional: `pip install -r requirements-minilm.txt` for the real MiniLM embeddings (large download).

## Demo order
1. Dashboard: run analysis on `data/sample_feedback_20.csv` (upload it). 2. Chatbot: "Which product is riskiest?" 3. RAG: "battery problems".
4. Agent: click the demo question (multi-tool, multi-round, see trace). 5. Predictive Agent: "Train both models" on the 20-row data
(it refuses: too few reviews), switch to the demo dataset, train again, evaluate, predict.

## Limitations (please read)
* VADER is a word list: on the 20-row sample it labels "The battery drains very quickly" neutral, "Good performance but expensive"
  positive and "Average product, nothing special" negative. It has no "mixed" label. Azure results are model estimates, not ground truth.
* DistilBERT SST-2 is not included; it would be English binary (positive/negative) with no neutral class.
* Complaint categories are keyword rules: a review can match several, wording outside the lists is missed.
* TF-IDF retrieval matches shared words, not meaning (e.g. "customer service good" can return a review that only shares "good").
  MiniLM embeddings fix part of this but were not run in the build environment.
* The rule-based agent/chatbot planners are fixed rules, not reasoning; the OpenAI and Gemini paths were tested with scripted/mock
  responses, not live keys. LLM wording is not verified against the raw reviews.
* Predictive models: labels are machine-generated (not human-verified), so models imitate the labeller. The demo dataset is synthetic
  template text, so its near-perfect scores are NOT real-world accuracy. Training is refused below 10 reviews per class.
  Scores are cross-validated estimates; final models are fitted on all rows.
* Single-user in-memory state; suitable for a classroom demo only. Do not upload personal data.

## Safeguards (final checks)
* CSV headers are matched ignoring case and spaces (`Customer_ID` is accepted).
* Any Azure SDK error (timeout, bad response, rejected key) falls back to VADER in Auto mode, and the dashboard shows a notice saying so.
* LLM report guard: if the model writes a number that is not in the Python-calculated KPIs (1-3 allowed for lists), the answer is rejected
  and the labelled template report is shown instead. This reduces invented figures; it does not prove the wording is correct.
* Provider note: the Chatbot and RAG answers use Gemini or Ollama (or a rule-based/extractive fallback). Only the AI Analyst Agent uses the
  OpenAI API (function calling). Every answer is labelled with what actually produced it.
* Charts load Chart.js from a CDN, so the browser needs internet access for the charts.
