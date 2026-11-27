"""V2 Flask dashboard: hybrid backend (Azure AI Language, VADER fallback)."""
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

import azure_backend
import backends
from kpis import compute_kpis, load_feedback
from report import build_template_report

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV = BASE_DIR / "data" / "sample_feedback.csv"
MAX_ROWS = 200  # protects the free Azure quota

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 1 * 1024 * 1024  # 1 MB upload limit

# One shared result: fine for a single-user student project
STATE = {"kpis": None, "report": None, "error": None, "notice": None,
         "source": None, "mode": "auto"}


def _fail(message):
    STATE.update(kpis=None, report=None, error=message, notice=None, source=None)


@app.get("/")
def index():
    return render_template("dashboard.html", state=STATE, max_rows=MAX_ROWS,
                           modes=backends.MODES)


@app.post("/analyze")
def analyze():
    mode = request.form.get("mode", "auto")
    STATE["mode"] = mode if mode in backends.MODES else "auto"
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
        STATE.update(kpis=kpis, report=build_template_report(kpis), error=None,
                     notice=notice, source=source)
    except azure_backend.BackendUnavailable as exc:
        _fail(f"Azure backend unavailable: {exc}")
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as exc:
        _fail(f"Could not process the file: {exc}")
    return index()


@app.errorhandler(413)
def too_large(_error):
    _fail("File is larger than 1 MB.")
    return index()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
