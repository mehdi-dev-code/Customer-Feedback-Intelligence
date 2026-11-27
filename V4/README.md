# V4 - OpenAI context chatbot + PowerPoint report
* Chatbot answers only from the calculated KPIs and up to 30 anonymised review excerpts (no customer IDs). History, "Clear chat".
* With `OPENAI_API_KEY` in `.env`: OpenAI answers. Without a key (or on an API error): a rule-based answer from the KPIs, clearly labelled.
* "Download PowerPoint" on the dashboard builds a 9-slide executive report from the KPIs and report text.
* Run: `py -3.11 -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install -r requirements.txt`, `copy .env.example .env`, `python app.py`, open http://127.0.0.1:8000.
