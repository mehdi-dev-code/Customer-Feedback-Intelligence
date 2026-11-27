"""V7 Flask dashboard (V6 + Predictive Intelligence agent with scikit-learn).
Sentiment: Azure AI Language, VADER fallback.  Report: Gemini/Ollama, template fallback.
KPIs are always calculated in Python (kpis.py), identical for every backend."""
import io
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

import azure_backend
import backends
import agent_core
import agent_tools
import chatbot
import executive_report
import llm_report
import ml_tools
import rag_engine
from kpis import compute_kpis, load_feedback

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "data" / "sample_feedback.csv"
MAX_ROWS = 200  # protects the free Azure quota

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB upload limit

# One shared result: fine for a single-user student project
STATE = {"kpis": None, "report": None, "error": None, "notice": None,
         "source": None, "mode": "auto", "report_mode": "auto", "rows": None}


def _fail(message):
    STATE.update(kpis=None, report=None, error=message, notice=None, source=None, rows=None)


NAV = [("/", "Dashboard"), ("/chat", "Chatbot"), ("/rag", "RAG Assistant"), ("/agent", "AI Analyst Agent"), ("/predict", "Predictive Agent")]
STATE["chat"] = []
STATE["engine"] = None
STATE["engine_for"] = None
STATE["agent_history"] = []
STATE.update(ml_choice="current", ml_upload=None, ml_upload_name=None, ml_history=[])
DEMO_CSV = BASE_DIR / "data" / "demo_labelled_240.csv"


@app.context_processor
def inject_nav():
    return {"nav_items": NAV}


def ensure_data():
    """Use the current analysis; if none yet, analyse the sample CSV with VADER."""
    if STATE["kpis"] is None:
        df = load_feedback(SAMPLE_CSV)
        result, _ = backends.run(df, "vader")
        kpis = compute_kpis(result)
        report, _ = llm_report.build_report(kpis, "template")
        STATE.update(kpis=kpis, report=report, error=None, source=SAMPLE_CSV.name + " (auto-loaded)",
                     notice=None, rows=result)


@app.get("/")
def index():
    return render_template("dashboard.html", state=STATE, max_rows=MAX_ROWS,
                           modes=backends.MODES, report_modes=llm_report.REPORT_MODES)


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
        STATE["chat"] = []
        STATE["engine"] = None
        STATE["agent_history"] = []
        STATE.update(kpis=kpis, report=report, error=None, source=source,
                     notice=" ".join(notices) or None, rows=result)
    except azure_backend.BackendUnavailable as exc:
        _fail(f"Azure backend unavailable: {exc}")
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as exc:
        _fail(f"Could not process the file: {exc}")
    return index()


@app.get("/download")
def download():
    rows = STATE["rows"]
    if rows is None:
        return Response("Run an analysis first.", status=400, mimetype="text/plain")
    buf = io.StringIO()
    rows.to_csv(buf, index=False)
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=analysed_feedback.csv"})


@app.get("/chat")
def chat_page():
    ensure_data()
    return render_template("chat.html", state=STATE, history=STATE["chat"])


@app.post("/chat/ask")
def chat_ask():
    ensure_data()
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question or len(question) > 1000:
        return jsonify(error="Enter a question (max 1000 characters)."), 400
    mode = "rules" if data.get("mode") == "rules" else "auto"
    res = chatbot.ask(question, STATE["chat"], STATE["kpis"], STATE["rows"], mode)
    STATE["chat"] += [{"role": "user", "content": question},
                      {"role": "assistant", "content": res["answer"]}]
    STATE["chat"] = STATE["chat"][-20:]
    return jsonify(res)


@app.post("/chat/clear")
def chat_clear():
    STATE["chat"] = []
    return jsonify(ok=True)


@app.get("/report.pptx")
def report_pptx():
    ensure_data()
    return send_file(executive_report.build_pptx(STATE["kpis"], STATE["report"]),
                     as_attachment=True, download_name="executive_report.pptx",
                     mimetype="application/vnd.openxmlformats-officedocument.presentationml.presentation")


def get_engine():
    """Build the index once per analysis (rebuilt when a new file is analysed)."""
    ensure_data()
    if STATE["engine"] is None or STATE["engine_for"] is not STATE["rows"]:
        STATE["engine"] = rag_engine.RagEngine(STATE["rows"])
        STATE["engine_for"] = STATE["rows"]
    return STATE["engine"]


def _num(value, default, lo, hi, cast):
    try:
        return min(max(cast(value), lo), hi)
    except (TypeError, ValueError):
        return default


@app.route("/rag", methods=["GET", "POST"])
def rag_page():
    engine = get_engine()
    q = {"question": "", "product": "", "threshold": 0.2, "top_k": 5, "mode": "auto"}
    result, hits = None, []
    if request.method == "POST":
        q["question"] = request.form.get("question", "").strip()[:500]
        q["product"] = request.form.get("product", "")
        if q["product"] not in engine.products():
            q["product"] = ""
        q["threshold"] = _num(request.form.get("threshold"), 0.2, 0.0, 1.0, float)
        q["top_k"] = _num(request.form.get("top_k"), 5, 1, 20, int)
        q["mode"] = "extractive" if request.form.get("mode") == "extractive" else "auto"
        if q["question"]:
            hits = engine.search(q["question"], q["top_k"], q["threshold"], q["product"] or None)
            result = rag_engine.answer(q["question"], hits, q["mode"])
    return render_template("rag.html", state=STATE, engine=engine, products=engine.products(),
                           q=q, result=result, hits=hits)


EVAL_CASES = [
    {"question": "battery problems", "expect_any": ["battery"]},
    {"question": "late shipping and delivery", "expect_any": ["delivery"]},
    {"question": "sound quality of the headphones", "expect_any": ["sound"], "product": "Headphones"},
    {"question": "camera quality", "expect_any": ["camera"], "product": "Mobile"},
    {"question": "camera quality", "expect_any": [], "product": "Headphones"},
    {"question": "battery life", "expect_any": ["battery"], "product": "Laptop"},
    {"question": "restaurant menu and pizza", "expect_any": []},
    {"question": "was the customer service good", "expect_any": ["support", "service"]},
]


@app.get("/rag/eval")
def rag_eval():
    engine = get_engine()
    rows = rag_engine.evaluate(engine, EVAL_CASES, top_k=3, threshold=0.2)
    passed = sum(r["verdict"].startswith("PASS") for r in rows)
    return render_template("rag_eval.html", state=STATE, engine=engine, rows=rows, passed=passed,
                           top_k=3, threshold=0.2)


def _agent_registry():
    ensure_data()
    return agent_tools.make_registry(lambda: STATE["kpis"], lambda: STATE["rows"], get_engine)


@app.get("/agent")
def agent_page():
    ensure_data()
    return render_template("agent.html", state=STATE)


@app.post("/agent/ask")
def agent_ask():
    registry = _agent_registry()
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question or len(question) > 1000:
        return jsonify(error="Enter a question (max 1000 characters)."), 400
    mode = "rules" if data.get("mode") == "rules" else "auto"
    res = agent_core.run_agent(registry, agent_tools.SYSTEM, STATE["agent_history"], question,
                               agent_tools.make_planner(lambda: STATE["kpis"]), mode)
    STATE["agent_history"] += [{"role": "user", "content": question},
                               {"role": "assistant", "content": res["answer"]}]
    STATE["agent_history"] = STATE["agent_history"][-agent_core.MAX_HISTORY * 2:]
    return jsonify(res)


@app.post("/agent/clear")
def agent_clear():
    STATE["agent_history"] = []
    return jsonify(ok=True)


def ml_dataset():
    """The labelled dataset the predictive agent works on: (DataFrame, source name)."""
    ensure_data()
    if STATE["ml_choice"] == "demo":
        return pd.read_csv(DEMO_CSV), "demo_labelled_240.csv (synthetic text, machine-generated labels)"
    if STATE["ml_choice"] == "upload" and STATE["ml_upload"] is not None:
        return STATE["ml_upload"], f"uploaded: {STATE['ml_upload_name']}"
    return STATE["rows"], f"current analysed dataset: {STATE['source']}"


@app.get("/predict")
def predict_page():
    _, source = ml_dataset()
    return render_template("predict.html", state=STATE, choice=STATE["ml_choice"], source=source,
                           min_per_class=ml_tools.MIN_PER_CLASS)


@app.post("/predict/dataset")
def predict_dataset():
    choice = request.form.get("choice", "current")
    if choice == "upload":
        f = request.files.get("file")
        try:
            df = pd.read_csv(f.stream) if f and f.filename else None
            if df is None:
                raise ValueError("choose a CSV file to upload")
            missing = [c for c in ["customer_id", "product", "feedback", "sentiment"] if c not in df.columns]
            if missing:
                raise ValueError(f"CSV is missing columns: {missing}")
            if len(df) > 5000:
                raise ValueError("CSV has more than 5000 rows")
            STATE.update(ml_upload=df, ml_upload_name=secure_filename(f.filename) or "upload.csv", ml_choice="upload", error=None)
        except (ValueError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            STATE["error"] = f"Could not use the labelled CSV: {exc}"
    else:
        STATE.update(ml_choice="demo" if choice == "demo" else "current", error=None)
    STATE["ml_history"] = []
    page = predict_page()
    STATE["error"] = None
    return page


@app.get("/predict/metrics")
def predict_metrics():
    return jsonify(metrics=ml_tools.load_metrics())


@app.post("/predict/ask")
def predict_ask():
    registry = ml_tools.make_registry(ml_dataset)
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question or len(question) > 1000:
        return jsonify(error="Enter a request (max 1000 characters)."), 400
    mode = "rules" if data.get("mode") == "rules" else "auto"
    # The profiling guard lives in the registry; keep one registry per app so "profile first" persists
    registry = STATE.setdefault("ml_registry_" + STATE["ml_choice"] + str(STATE["ml_upload_name"]), registry)
    res = agent_core.run_agent(registry, ml_tools.SYSTEM, STATE["ml_history"], question,
                               ml_tools.make_planner(), mode)
    STATE["ml_history"] += [{"role": "user", "content": question}, {"role": "assistant", "content": res["answer"]}]
    STATE["ml_history"] = STATE["ml_history"][-agent_core.MAX_HISTORY * 2:]
    return jsonify(res)


@app.post("/predict/clear")
def predict_clear():
    STATE["ml_history"] = []
    return jsonify(ok=True)


@app.errorhandler(413)
def too_large(_error):
    _fail("File is larger than 1 MB.")
    return index()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
