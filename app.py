"""LoanDefend - Flask web app (single prediction + batch screening + demo).
Run:  python app.py   then open http://127.0.0.1:5000
Train first:  python train.py
"""
import os, json, base64
import joblib
import pandas as pd
from flask import Flask, render_template, request
from loan_features import prepare_input

BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)                       # always work relative to this file

# ---- change the app name here (appears everywhere in the UI) ----
APP_NAME = "LoanDefend"
TAGLINE = "Intelligent Loan Sanction Prediction System"
MAX_ROWS = 1000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024      # 2 MB upload limit

model = joblib.load("models/model.joblib")
encoders = joblib.load("models/encoders.joblib")
with open("models/meta.json") as f:
    meta = json.load(f)


@app.context_processor
def inject_names():
    return {"app_name": APP_NAME, "tagline": TAGLINE}


def predict_df(raw):
    X = prepare_input(raw, encoders, meta)
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    out = raw.copy().reset_index(drop=True)
    for c in out.columns:                                      # tidy values such as 'Not Graduate'
        if not pd.api.types.is_numeric_dtype(out[c]):
            out[c] = out[c].astype(str).str.replace("'", "", regex=False)
    out["Decision"] = ["Loan Approved" if p == 1 else "Loan Not Approved" for p in pred]
    out["Approval_Probability_%"] = (proba * 100).round(1)
    conf = [p if d == 1 else 1 - p for p, d in zip(proba, pred)]
    out["Confidence_%"] = [round(c * 100, 1) for c in conf]
    out["Risk_Level"] = ["Low risk" if p >= 0.75 else "Medium risk" if p >= 0.5 else "High risk"
                         for p in proba]
    return out


def build_report(raw):
    """Run predictions for many rows and package them for the batch page."""
    required = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
                "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
                "Loan_Amount_Term", "Credit_History", "Property_Area"]
    raw = raw.rename(columns=lambda c: str(c).strip())
    missing = [c for c in required if c not in raw.columns]
    if missing:
        raise ValueError("these columns are missing: " + ", ".join(missing))
    if raw.empty:
        raise ValueError("the file has no rows.")
    if len(raw) > MAX_ROWS:
        raise ValueError(f"please upload at most {MAX_ROWS} rows.")
    raw = raw.drop(columns=["Loan_Status"], errors="ignore")
    out = predict_df(raw)
    first = ["Decision", "Risk_Level", "Confidence_%", "Approval_Probability_%"]
    idcols = [c for c in out.columns if c.lower() in ("loan_id", "applicant_id", "id")]
    rest = [c for c in out.columns if c not in first + idcols]
    out = out[idcols + first + rest]                  # ID, result columns, then inputs
    approved = int((out["Decision"] == "Loan Approved").sum())
    csv_b64 = base64.b64encode(out.to_csv(index=False).encode()).decode()
    return {"html": out.to_html(index=False, classes="tbl", border=0),
            "total": len(out), "approved": approved,
            "rejected": len(out) - approved, "csv_b64": csv_b64,
            "avg_prob": round(float(out["Approval_Probability_%"].mean()), 1),
            "avg_loan": int(pd.to_numeric(out["LoanAmount"], errors="coerce").mean() or 0)}


@app.route("/", methods=["GET", "POST"])
def index():
    result, form = None, {}
    if request.method == "POST":
        form = request.form.to_dict()
        result = predict_df(pd.DataFrame([form])).iloc[0].to_dict()
    return render_template("index.html", result=result, form=form,
                           best=meta["best_model"], m=meta["metrics"])


@app.route("/batch", methods=["GET", "POST"])
def batch():
    table, error = None, None
    if request.method == "POST":
        f = request.files.get("file")
        if not f or not f.filename.lower().endswith(".csv"):
            error = "Please choose a .csv file."
        else:
            try:
                table = build_report(pd.read_csv(f))
            except Exception as e:
                error = f"Could not process the file: {e}"
    return render_template("batch.html", table=table, error=error)


@app.route("/demo")
def demo():
    """One-click demo: screens 15 random applicants from the dataset."""
    table, error = None, None
    try:
        raw = pd.read_csv("data/loan_data.csv").sample(15)     # new random sample each click
        raw = raw.drop(columns=["Loan_Status"], errors="ignore")
        table = build_report(raw)
    except Exception as e:
        error = f"Demo data not available: {e}"
    return render_template("batch.html", table=table, error=error, demo=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", port=port, debug=False)
