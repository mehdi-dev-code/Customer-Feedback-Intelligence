"""V6 Flask dashboard (updated).
Sentiment: Azure AI Language, VADER fallback.  Report: Gemini/Ollama, template fallback.
KPIs are always calculated in Python (kpis.py), identical for every backend."""
import io
from pathlib import Path

import pandas as pd
from flask import Flask, Response, send_file, render_template, request, session, redirect, url_for
from werkzeug.utils import secure_filename

import azure_backend
import backends
import llm_report
import chatbot
import executive_report
import business_agent
import ml_agent
import os
from kpis import compute_kpis, load_feedback

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "data" / "sample_feedback.csv"
MAX_ROWS = 200  # protects the free Azure quota

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB upload limit

# One shared result: fine for a single-user student project
STATE = {"kpis": None, "report": None, "error": None, "notice": None,
         "source": None, "mode": "auto", "report_mode": "auto", "rows": None,
         "chat_error": None, "chat_model": None}


def _fail(message):
    STATE.update(kpis=None, report=None, error=message, notice=None, source=None, rows=None)


@app.get("/")
def index():
    return render_template("dashboard.html", state=STATE, max_rows=MAX_ROWS,
                           modes=backends.MODES, report_modes=llm_report.REPORT_MODES,
                           chat_history=session.get("chat_history", []),
                           business_history=session.get("business_history", []),
                           business_traces=session.get("business_traces", []),
                           business_error=session.get("business_error"),
                           business_model=session.get("business_model"),
                           ml_profile=session.get("ml_profile"), ml_results=session.get("ml_results"),
                           ml_prediction=session.get("ml_prediction"), ml_error=session.get("ml_error"))


@app.post("/analyze")
def analyze():
    mode = request.form.get("mode", "auto")
    report_mode = request.form.get("report_mode", "auto")
    STATE["mode"] = mode if mode in backends.MODES else "auto"
    STATE["report_mode"] = report_mode if report_mode in llm_report.REPORT_MODES else "auto"
    file = request.files.get("file")
    try:
        if file and file.filename:
            source = secure_filename(file.filename) or "uploaded.csv"
            df = load_feedback(file.stream)
        else:
            source = SAMPLE_CSV.name
            df = load_feedback(SAMPLE_CSV)
        if len(df) > MAX_ROWS:
            raise ValueError(f"File has {len(df)} rows; the limit is {MAX_ROWS}.")
        result, notice = backends.run(df, STATE["mode"])
        kpis = compute_kpis(result)
        report, report_notice = llm_report.build_report(kpis, STATE["report_mode"])
        notices = [n for n in (notice, report_notice) if n]
        STATE.update(kpis=kpis, report=report, error=None, source=source,
                     notice=" ".join(notices) or None, rows=result)
    except azure_backend.BackendUnavailable as exc:
        _fail(f"Azure backend unavailable: {exc}")
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as exc:
        _fail(f"Could not process the file: {exc}")
    return index()


@app.post("/chat")
def chat():
    question = request.form.get("question", "").strip()
    if STATE["kpis"] is None or STATE["rows"] is None:
        STATE["chat_error"] = "Run a feedback analysis before asking the chatbot."
        return redirect(url_for("index"))
    if not question:
        STATE["chat_error"] = "Please enter a question."
        return redirect(url_for("index"))
    history = session.get("chat_history", [])
    try:
        response, model = chatbot.answer_question(question, history, STATE["kpis"], STATE["rows"])
        history.extend([{"role": "user", "content": question[:2000]},
                        {"role": "assistant", "content": response[:1500]}])
        session["chat_history"] = history[-4:]
        STATE["chat_model"] = model
        STATE["chat_error"] = None
    except chatbot.ChatUnavailable as exc:
        # No key / API problem: answer from the calculated KPIs instead (clearly labelled)
        response = chatbot.fallback_answer(question, STATE["kpis"], STATE["rows"])
        history.extend([{"role": "user", "content": question[:2000]},
                        {"role": "assistant", "content": response[:1500]}])
        session["chat_history"] = history[-4:]
        STATE["chat_model"] = "Rule-based answer from calculated KPIs (no AI model)"
        STATE["chat_error"] = f"AI model not used: {exc}"
    return redirect(url_for("index"))


@app.post("/clear-chat")
def clear_chat():
    session.pop("chat_history", None)
    STATE["chat_error"] = None
    return redirect(url_for("index"))


@app.post("/business-agent")
def business_agent_route():
    question = request.form.get("question", "").strip()
    if STATE["kpis"] is None or STATE["rows"] is None:
        STATE["chat_error"] = "Run a feedback analysis before using the Business Analyst."
        return redirect(url_for("index"))
    if not question:
        STATE["chat_error"] = "Please enter a Business Analyst question."
        return redirect(url_for("index"))
    history = session.get("business_history", [])
    notice = None
    try:
        answer, model, traces = business_agent.ask_business_agent(
            question, history, STATE["kpis"], STATE["rows"])
    except Exception as exc:
        # No key, quota, network or tool-round problem: run the same tools with the rule-based planner.
        code = getattr(exc, "status_code", None)
        reason = (str(exc) if ("OPENAI_API_KEY" in str(exc) or "maximum tool" in str(exc)) else
                  "OpenAI authentication failed" if code == 401 else
                  "OpenAI quota/rate limit reached" if code == 429 else
                  "OpenAI request failed")
        answer, model, traces = business_agent.rule_based_agent(
            question, history, STATE["kpis"], STATE["rows"])
        notice = f"OpenAI not used ({reason}). Fallback planner used."
    history.extend([{"role": "user", "content": question[:2000]},
                    {"role": "assistant", "content": answer[:1500]}])
    session["business_history"] = history[-6:]
    session["business_traces"] = traces
    session["business_model"] = model
    session["business_error"] = notice
    return redirect(url_for("index"))


@app.post("/clear-business-agent")
def clear_business_agent():
    session.pop("business_history", None)
    session.pop("business_traces", None)
    session.pop("business_error", None)
    session.pop("business_model", None)
    return redirect(url_for("index"))



@app.post("/ml/profile")
def ml_profile():
    if STATE["rows"] is None:
        session["ml_error"] = "Run feedback analysis first."
    else:
        session["ml_profile"] = ml_agent.profile_dataset(STATE["rows"])
        session.pop("ml_error", None)
    return redirect(url_for("index"))


@app.post("/ml/train")
def ml_train():
    if STATE["rows"] is None:
        session["ml_error"] = "Run feedback analysis first."
    else:
        task = request.form.get("task", "binary")
        try:
            result = ml_agent.train_models(STATE["rows"], task)
            session["ml_results"] = result
            session["ml_profile"] = ml_agent.profile_dataset(STATE["rows"])
            session["ml_error"] = None if result.get("trained") else result.get("reason")
        except Exception as exc:
            session["ml_error"] = str(exc)
    return redirect(url_for("index"))


@app.post("/ml/predict")
def ml_predict():
    try:
        session["ml_prediction"] = ml_agent.predict_customer_feedback(
            request.form.get("feedback", ""), request.form.get("task", "binary"),
            request.form.get("model_name", "Logistic Regression"))
        session.pop("ml_error", None)
    except Exception as exc:
        session["ml_error"] = str(exc)
    return redirect(url_for("index"))


@app.get("/download")
def download():
    rows = STATE["rows"]
    if rows is None:
        return Response("Run an analysis first.", status=400, mimetype="text/plain")
    buf = io.StringIO()
    rows.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=analysed_feedback.csv"})


@app.get("/report.pptx")
def report_pptx():
    if STATE["kpis"] is None or STATE["report"] is None:
        return Response("Run an analysis first.", status=400, mimetype="text/plain")
    return send_file(executive_report.build_pptx(STATE["kpis"], STATE["report"]), as_attachment=True,
                     download_name="executive_report.pptx",
                     mimetype="application/vnd.openxmlformats-officedocument.presentationml.presentation")


@app.errorhandler(413)
def too_large(_error):
    _fail("File is larger than 1 MB.")
    return index()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
