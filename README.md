# Customer Feedback Intelligence

A Flask web app that turns a CSV of customer reviews into sentiment results, business KPIs, charts and an executive report. On top of that it adds a grounded chatbot, a RAG assistant, a tool-calling AI business analyst and a predictive-model agent.

It uses a **hybrid architecture**: cloud services (Azure AI Language, Gemini, OpenAI) are used only when you configure them. Without any API key everything still runs locally with open-source fallbacks, and **every page labels which backend actually produced the result**.

> Student project built in seven incremental versions (`V1` to `V7`). `V7` contains everything and is the one to run.

## Contents
- [Features](#features)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Input data](#input-data)
- [Demo walkthrough](#demo-walkthrough)
- [Versions](#versions)
- [Project structure](#project-structure)
- [Design principles](#design-principles)
- [Testing status](#testing-status)
- [Limitations](#limitations)
- [Security and privacy](#security-and-privacy)
- [Troubleshooting](#troubleshooting)

## Features

| Page | What it does |
|---|---|
| **Dashboard** | Upload a CSV (or use the sample), sentiment and key phrases per review, KPIs (counts, percentages, net sentiment, product-wise results, complaint categories), Chart.js charts, results table, CSV download, executive report, PowerPoint download |
| **Chatbot** | Answers questions about the *current* dataset using the calculated KPIs and a few anonymised review excerpts. Keeps conversation history and has a clear-chat button |
| **RAG Assistant** | Embeds the reviews, searches them by cosine similarity (Top-K, minimum-similarity threshold, product filter) and answers only from the retrieved reviews, showing sources and similarity scores. Includes an evaluation page |
| **AI Analyst Agent** | Picks and runs five Python tools (`calculate_average`, `get_business_kpis`, `get_product_performance`, `get_complaint_analysis`, `search_customer_feedback`) over several rounds and shows an execution trace (tool, status, duration) |
| **Predictive Agent** | Trains TF-IDF + Logistic Regression and Random Forest models (binary: negative vs non-negative, and 3-class), shows metrics, and predicts new reviews with probabilities and an uncertainty flag |

## How it works

```
CSV (customer_id, product, feedback)
        |
        v
 validate + clean  ----------------------------->  errors shown on the page
        |
        v
 sentiment + key phrases
   Azure AI Language  --(no key / error)-->  VADER + YAKE (local)
        |
        v
 KPIs and complaint categories   <-- calculated in Python only, same for every backend
        |
        +--> Dashboard, charts, CSV download, PowerPoint
        +--> Executive report:   Gemini / Ollama  --(unavailable / bad numbers)-->  template report
        +--> Chatbot:            Gemini / Ollama  -->  rule-based answer from the KPIs
        +--> RAG assistant:      MiniLM + FAISS   -->  TF-IDF fallback;  answer: Gemini / Ollama --> extractive
        +--> Analyst agent:      OpenAI function calling  -->  rule-based planner (same real tools)
        +--> Predictive agent:   scikit-learn models, orchestrated like the analyst agent
```

| Feature | Preferred backend | Fallback (no key needed) |
|---|---|---|
| Sentiment and key phrases | Azure AI Language | VADER + YAKE |
| Executive report | Gemini or Ollama | Template report, clearly labelled |
| Chatbot | Gemini or Ollama | Rule-based answers from the KPIs |
| RAG retrieval | MiniLM embeddings + FAISS | TF-IDF vectors with NumPy search |
| RAG answer | Gemini or Ollama | Retrieved reviews listed verbatim |
| Analyst and predictive agents | OpenAI function calling | Rule-based planner running the same tools |

## Quick start

Requires **Python 3.11 or newer**. Run the final version, `V7`.

**Windows (PowerShell)**
```powershell
cd V7
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env        # optional: add keys; never share or commit .env
python app.py
```

**macOS / Linux**
```bash
cd V7
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # optional: add keys; never share or commit .env
python app.py
```

Open <http://127.0.0.1:8000>. With no keys it runs on VADER, YAKE, TF-IDF and rule-based answers.

Optional, for real semantic embeddings (large download): `pip install -r requirements-minilm.txt`.

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope Process Bypass` first.

## Configuration

All settings are optional and go in a local `.env` file (copy from `.env.example`). Never commit `.env`; it is git-ignored.

| Variable | Used for |
|---|---|
| `AZURE_LANGUAGE_ENDPOINT`, `AZURE_LANGUAGE_KEY` | Azure AI Language sentiment and key phrases |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Executive report, chatbot and RAG answers via Gemini |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | Same, using a local Ollama server instead of Gemini |
| `OPENAI_API_KEY`, `OPENAI_MODEL` | Analyst and predictive agents (function calling). Default model `gpt-4o-mini`; the API needs billing, separate from a ChatGPT subscription |

## Input data

**Reviews CSV** (dashboard, chatbot, RAG, analyst agent) needs these columns. Header case and surrounding spaces are ignored.

```csv
customer_id,product,feedback
C001,Laptop,"Battery life is excellent but the fan is loud."
C002,Headphones,"Stopped working after two weeks."
```

Limits: 1 MB and 200 rows per upload. Missing columns, empty files, blank rows and encoding errors produce a readable message instead of a crash.

**Labelled CSV** (predictive agent only) additionally needs a `sentiment` column (`positive`, `neutral` or `negative`). Training is refused until the data is profiled and each class has at least 10 reviews.

Sample files in `V7/data/`:

| File | Purpose |
|---|---|
| `sample_feedback.csv` | Small default sample (12 reviews) |
| `sample_feedback_20.csv` | 20 reviews used in the demo; too small to train on, on purpose |
| `demo_labelled_240.csv` | 240 **synthetic** reviews with machine-generated labels, for demonstrating the predictive pipeline only |

## Demo walkthrough

1. **Dashboard:** upload `V7/data/sample_feedback_20.csv` and run the analysis. Check the "backend used" label and the charts (they load Chart.js from a CDN, so you need internet access).
2. **Chatbot:** ask "Which product is riskiest?"
3. **RAG Assistant:** ask "battery problems", then try an unrelated question to see the "not enough evidence" response. Open the evaluation page.
4. **AI Analyst Agent:** click the demo question and read the execution trace.
5. **Predictive Agent:** ask it to "Train both models" on the 20-row data (it refuses), switch to the demo dataset, then train, evaluate and predict.

## Versions

Each folder runs on its own.

| Folder | Adds |
|---|---|
| `V1` | Azure AI Language only: CSV upload, sentiment, key phrases, KPIs (plus `run_v1.py` and `test_azure.py` to check Azure access) |
| `V2` | Hybrid router: Azure, with VADER + YAKE fallback and the same KPIs for every backend |
| `V3` | CSV download, review table, executive report (Gemini, Ollama or template), invented-number guard |
| `V4` | OpenAI context chatbot with rule-based fallback, PowerPoint report |
| `V5` | Business analyst agent (OpenAI function calling, rule-based fallback) with execution trace |
| `V6` | Predictive models with profile-first guard, baselines and saved metrics |
| `V7` | Complete application: RAG assistant, tool-calling predictive agent, separate pages for chat, RAG, agent and predictions |

## Project structure

```
feedback-intelligence/
|-- README.md
|-- .gitignore
|-- V1/ ... V6/            earlier versions, same layout as V7 where applicable
`-- V7/
    |-- app.py             Flask routes and in-memory session state
    |-- kpis.py            CSV validation and all KPI calculations
    |-- backends.py        Azure / VADER selection and fallback notices
    |-- azure_backend.py   Azure AI Language client
    |-- vader_backend.py   VADER sentiment + YAKE key phrases
    |-- report.py          Template report (no AI)
    |-- llm_report.py      Gemini / Ollama report with number guard
    |-- llm_client.py      Shared Gemini / Ollama chat client
    |-- chatbot.py         Context-grounded chatbot and rule-based answers
    |-- rag_engine.py      Embeddings, similarity search, grounded answers
    |-- agent_core.py      Tool-calling loop (OpenAI or rule-based planner)
    |-- agent_tools.py     The five analyst tools
    |-- ml_tools.py        Profiling, training, evaluation, prediction tools
    |-- executive_report.py  PowerPoint generation
    |-- make_demo_dataset.py Builds the synthetic labelled demo dataset
    |-- templates/         Dashboard, chat, RAG, RAG evaluation, agent, predict
    |-- data/              Sample CSV files
    |-- requirements.txt
    |-- requirements-minilm.txt   Optional MiniLM embeddings
    `-- .env.example       Placeholders only
```

## Design principles

- **Numbers come from Python, not the LLM.** Counts, percentages, net sentiment, product KPIs and model metrics are calculated in code. If a model-written report contains a number that is not in the KPIs, it is rejected and the template report is shown instead.
- **No customer IDs go to an LLM.** Prompts contain aggregated KPIs and anonymised review excerpts only; RAG sources are referenced by row number.
- **Grounded answers.** The chatbot answers from the current dataset; the RAG assistant answers only from retrieved reviews and says so when nothing passes the similarity threshold.
- **Labelled fallbacks.** If Azure, Gemini, Ollama or OpenAI is missing or fails, the app falls back automatically, shows a notice and labels the result.
- **Honest ML.** Labels are treated as machine-generated, not human-verified. The predictive agent profiles before training, refuses when classes are too small, uses stratified cross-validation and reports a majority-class baseline, uncertainty and cautions.
- **Secrets stay local.** Keys are read from environment variables, never hard-coded, printed or committed.

## Testing status

Checked with scripted tests and mocks: CSV validation and error handling, HTML escaping, Azure-to-VADER and LLM-to-template fallbacks, the invented-number guard, all pages and routes, PowerPoint export, RAG with relevant and irrelevant questions (8 of 8 evaluation cases using the TF-IDF fallback), a multi-tool multi-round agent run, a mocked OpenAI tool-calling session, and predictive training and prediction on the demo dataset.

**Not verified end to end:** live Azure AI Language (the author's free credit expired), live Gemini, Ollama and OpenAI calls, and MiniLM embeddings with FAISS. Those paths are implemented and fall back to labelled alternatives when unavailable. There is no automated test suite in the repository.

## Limitations

- **VADER** is a word-list method for short English text. It misses sarcasm and mixed opinions and has no "mixed" label. Azure results are model estimates, not ground truth.
- **DistilBERT SST-2** is not included. It would be English-only, positive/negative with no neutral class.
- **Complaint categories** are keyword rules. A review can match several, and wording outside the lists is missed.
- **TF-IDF retrieval** matches shared words, not meaning. MiniLM embeddings improve this but are optional.
- **Rule-based planners** (chatbot, agents without an API key) follow fixed rules; they are not reasoning. LLM wording is not verified against the raw reviews.
- **Predictive models** imitate the labelling method. The demo dataset is synthetic template text, so its near-perfect scores are **not** real-world accuracy.
- **Small samples** make percentages unstable.
- **State is in memory** and shared by all visitors. Suitable for a single-user classroom demo.

See `V7/README.md` for the full notes.

## Security and privacy

- `.env` and `.env.*` are git-ignored; `.env.example` (placeholders only) is tracked.
- The app runs Flask's development server on `127.0.0.1` with `debug` off. It is not hardened for production or public hosting.
- Do not upload personal or confidential customer data. If you enable Gemini or OpenAI, aggregated KPIs and short anonymised review excerpts are sent to that provider.
- Saved scikit-learn models use `joblib` (pickle). Only load model files you created yourself.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass`, then activate again |
| `faiss-cpu` fails to install | The RAG assistant falls back to NumPy search; the page shows which method is used |
| Charts are blank | Chart.js loads from a CDN; check your internet connection |
| Port 8000 already in use | Stop the other process, or change `port=8000` at the bottom of `app.py` |
| "Azure was not used" notice | Missing or invalid Azure key or endpoint, or an Azure error. VADER results are shown instead |
| "Training deferred" in the predictive agent | Profile the data first and make sure each class has at least 10 reviews |
| Gemini or OpenAI errors | Check the key in `.env`, restart the app, and confirm billing for the OpenAI API |
