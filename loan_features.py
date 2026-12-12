"""Shared preprocessing + feature engineering used by BOTH train.py and app.py.
Keeping it in one file guarantees training and prediction use identical logic."""
import numpy as np
import pandas as pd

CAT_COLS = ["Gender", "Married", "Education", "Self_Employed", "Property_Area"]
NUM_COLS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount",
            "Loan_Amount_Term", "Credit_History"]


def clean_dependents(series):
    """'3+' -> 3, everything else -> number."""
    s = series.astype(str).str.replace("+", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def engineer_features(df):
    """Takes encoded raw columns, returns raw + engineered features (31 total)."""
    d = df.copy()
    total = d["ApplicantIncome"] + d["CoapplicantIncome"]
    # --- income features
    d["total_income"] = total
    d["income_diff"] = d["ApplicantIncome"] - d["CoapplicantIncome"]
    d["income_ratio"] = d["ApplicantIncome"] / (d["CoapplicantIncome"] + 1)
    d["income_log"] = np.log1p(total)
    d["applicant_log"] = np.log1p(d["ApplicantIncome"])
    d["coapplicant_log"] = np.log1p(d["CoapplicantIncome"])
    d["has_coapplicant"] = (d["CoapplicantIncome"] > 0).astype(int)
    d["coapplicant_share"] = d["CoapplicantIncome"] / (total + 1)
    d["income_per_dependent"] = total / (d["Dependents"] + 1)
    # --- loan features
    d["loan_log"] = np.log1p(d["LoanAmount"])
    d["loan_sqrt"] = np.sqrt(d["LoanAmount"])
    d["loan_to_income_ratio"] = d["LoanAmount"] / (d["ApplicantIncome"] + 1)
    d["loan_to_total_income"] = d["LoanAmount"] / (total + 1)
    d["emi"] = d["LoanAmount"] / d["Loan_Amount_Term"]
    d["balance_income"] = total - d["emi"] * 1000
    # --- credit interactions
    d["credit_with_income"] = d["Credit_History"] * total
    d["credit_with_loan"] = d["Credit_History"] * d["LoanAmount"]
    d["credit_with_property"] = d["Credit_History"] * d["Property_Area"]
    # --- term + dependents
    d["loan_term_years"] = d["Loan_Amount_Term"] / 12
    d["has_dependents"] = (d["Dependents"] > 0).astype(int)
    return d


def _norm(v):
    return str(v).replace("'", "").replace('"', "").strip().lower()


def prepare_input(raw, encoders, meta):
    """Used by the Flask app: raw applicant rows -> model-ready feature frame."""
    d = raw.copy()
    defaults = meta["defaults"]
    for c in CAT_COLS + NUM_COLS + ["Dependents"]:
        if c not in d.columns:
            d[c] = np.nan
    d["Dependents"] = clean_dependents(d["Dependents"])
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    for c in NUM_COLS + ["Dependents"]:
        d[c] = d[c].fillna(defaults[c])
    for c in CAT_COLS:
        enc = encoders[c]
        # match values ignoring quotes / case, because the dataset stores some values
        # with quote marks (e.g. 'Not Graduate') while the web form sends Not Graduate
        lookup = {_norm(k): k for k in enc.classes_}
        fallback = lookup.get(_norm(defaults[c]), enc.classes_[0])
        d[c] = enc.transform(d[c].map(lambda v: lookup.get(_norm(v), fallback)))
    d = engineer_features(d[CAT_COLS + ["Dependents"] + NUM_COLS])
    return d[meta["features"]]
