"""LoanDefend - hyper-parameter tuning (reduces overfitting, improves ROC-AUC).
Run AFTER train.py:   python tune.py        (takes about 3-8 minutes)

What it does
1. Repeats the same preprocessing + 31 features + 80/20 split as train.py
2. Searches simpler / more regularised Random Forest and Gradient Boosting settings
   using 5-fold stratified CV on the TRAINING data only (SMOTE inside each fold)
3. Evaluates the tuned models once on the untouched test set
4. Saves outputs/tuned_metrics.csv and, if the tuned model has a better CV ROC-AUC
   than the one from train.py, replaces models/ so the web app uses it.
"""
import os, json, warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from loan_features import CAT_COLS, NUM_COLS, clean_dependents, engineer_features

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
N_ITER = int(os.environ.get("TUNE_ITER", 30))      # number of random settings tried per model

# ---------------------------------------------------------------- same preprocessing as train.py
df = pd.read_csv("data/loan_data.csv").drop(columns=["Loan_ID"])
df["Dependents"] = clean_dependents(df["Dependents"])
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})
defaults = {}
for c in NUM_COLS + ["Dependents"]:
    defaults[c] = float(df[c].median()); df[c] = df[c].fillna(defaults[c])
for c in CAT_COLS:
    defaults[c] = str(df[c].mode()[0]); df[c] = df[c].fillna(defaults[c])
for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
    q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75); iqr = q3 - q1
    df = df[(df[c] >= q1 - 1.5 * iqr) & (df[c] <= q3 + 1.5 * iqr)]
df = df.reset_index(drop=True)
encoders = {}
for c in CAT_COLS:
    encoders[c] = LabelEncoder().fit(df[c].astype(str)); df[c] = encoders[c].transform(df[c].astype(str))
y = df["Loan_Status"].astype(int)
X = engineer_features(df.drop(columns=["Loan_Status"]))
FEATURES = list(X.columns)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Rows: train {len(X_train)}, test {len(X_test)}, features {len(FEATURES)}")


def make_pipe(clf):
    return Pipeline([("scaler", StandardScaler()), ("smote", SMOTE(random_state=SEED)), ("clf", clf)])

spaces = {
    "Random Forest": (make_pipe(RandomForestClassifier(class_weight="balanced", random_state=SEED, n_jobs=-1)), {
        "clf__n_estimators": [100, 200, 300],
        "clf__max_depth": [3, 4, 5, 6, 8],
        "clf__min_samples_leaf": [3, 5, 8, 12],
        "clf__min_samples_split": [10, 20, 30],
        "clf__max_features": ["sqrt", 0.3, 0.5]}),
    "Gradient Boosting": (make_pipe(GradientBoostingClassifier(random_state=SEED)), {
        "clf__n_estimators": [50, 100, 150],
        "clf__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "clf__max_depth": [2, 3, 4],
        "clf__min_samples_leaf": [5, 10, 15],
        "clf__subsample": [0.6, 0.8]}),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, tuned = [], {}
for name, (pipe, grid) in spaces.items():
    print(f"\nTuning {name} ({N_ITER} settings x 5 folds) ...")
    search = RandomizedSearchCV(pipe, grid, n_iter=N_ITER, scoring="roc_auc", cv=skf,
                                random_state=SEED, n_jobs=1, refit=True)
    search.fit(X_train, y_train)
    best = search.best_estimator_
    pred, proba = best.predict(X_test), best.predict_proba(X_test)[:, 1]
    row = {"Model": name,
           "Train Accuracy": accuracy_score(y_train, best.predict(X_train)),
           "Test Accuracy": accuracy_score(y_test, pred),
           "Precision": precision_score(y_test, pred), "Recall": recall_score(y_test, pred),
           "F1-Score": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, proba),
           "CV ROC-AUC": search.best_score_}
    rows.append(row); tuned[name] = best
    print("Best settings:", {k.replace("clf__", ""): v for k, v in search.best_params_.items()})
    print(f"CV AUC {row['CV ROC-AUC']:.4f} | test acc {row['Test Accuracy']:.4f} | "
          f"test AUC {row['ROC-AUC']:.4f} | train acc {row['Train Accuracy']:.4f}")

res = pd.DataFrame(rows).round(4)
res.to_csv("outputs/tuned_metrics.csv", index=False)
print("\n=== TUNED RESULTS ===\n", res.to_string(index=False))

# ---------------------------------------------------------------- keep the better model
best_name = res.sort_values("CV ROC-AUC", ascending=False).iloc[0]["Model"]
old_cv = None
if os.path.exists("outputs/cv_results.csv"):
    old = pd.read_csv("outputs/cv_results.csv")
    old_cv = old["Roc_auc (mean)"].max()
new_cv = float(res["CV ROC-AUC"].max())
print(f"\nCV ROC-AUC  before tuning: {old_cv}   after tuning: {new_cv:.4f}")
if old_cv is None or new_cv >= old_cv:
    model = tuned[best_name]
    joblib.dump(model, "models/model.joblib")
    joblib.dump(model.named_steps["scaler"], "models/scaler.joblib")
    joblib.dump(encoders, "models/encoders.joblib")
    m = res[res.Model == best_name].iloc[0].to_dict(); m.pop("CV ROC-AUC", None)
    with open("models/meta.json", "w") as f:
        json.dump({"features": FEATURES, "defaults": defaults, "best_model": best_name, "metrics": m}, f, indent=2)
    print(f"Saved tuned {best_name} to models/  (the web app now uses it).")
else:
    print("Tuned model was not better in cross-validation, so models/ was left unchanged.")
