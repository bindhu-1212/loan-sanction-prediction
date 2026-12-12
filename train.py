"""LoanDefend - training pipeline (AI-ML-015).
Run:  python train.py
Needs: data/loan_data.csv  (614 rows x 13 columns)
Creates: models/, outputs/charts/*.png, outputs/metrics.csv, outputs/cv_results.csv
"""
import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix, log_loss)
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE
from loan_features import CAT_COLS, NUM_COLS, clean_dependents, engineer_features

warnings.filterwarnings("ignore")
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # run from anywhere
SEED = 42
DATA = "data/loan_data.csv"
CHART_DIR, MODEL_DIR, OUT_DIR = "outputs/charts", "models", "outputs"
for p in (CHART_DIR, MODEL_DIR, OUT_DIR):
    os.makedirs(p, exist_ok=True)
sns.set_theme(style="whitegrid")


def save(name):
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/{name}.png", dpi=150)
    plt.close()


# ------------------------------------------------------------------ 1. LOAD
df = pd.read_csv(DATA)
print("Step 1 - shape:", df.shape)
print("Missing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("Class distribution (%):\n", (df["Loan_Status"].value_counts(normalize=True) * 100).round(1))

# ------------------------------------------------------------ 2. PREPROCESS
df = df.drop(columns=["Loan_ID"])
df["Dependents"] = clean_dependents(df["Dependents"])
df["Loan_Status"] = df["Loan_Status"].map({"Y": 1, "N": 0})

# keep raw copy for EDA charts
raw_eda = df.copy()

# defaults used later by the Flask app for blank inputs
defaults = {}
for c in NUM_COLS + ["Dependents"]:
    defaults[c] = float(df[c].median())
    df[c] = df[c].fillna(defaults[c])               # median for numeric
for c in CAT_COLS:
    defaults[c] = str(df[c].mode()[0])
    df[c] = df[c].fillna(defaults[c])               # mode for categorical

# IQR outlier removal
before = len(df)
for c in ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]:
    q1, q3 = df[c].quantile(0.25), df[c].quantile(0.75)
    iqr = q3 - q1
    df = df[(df[c] >= q1 - 1.5 * iqr) & (df[c] <= q3 + 1.5 * iqr)]
df = df.reset_index(drop=True)
print(f"Step 2 - outlier removal: {before} -> {len(df)} rows")

# ------------------------------------------------------ 3. ENCODE + FEATURES
encoders = {}
for c in CAT_COLS:
    encoders[c] = LabelEncoder().fit(df[c].astype(str))
    df[c] = encoders[c].transform(df[c].astype(str))

y = df["Loan_Status"].astype(int)
X = engineer_features(df.drop(columns=["Loan_Status"]))
FEATURES = list(X.columns)
print(f"Step 3 - total features: {len(FEATURES)}")
assert len(FEATURES) >= 25, "Need 25+ features"

# ------------------------------------------------------------- 4. EDA CHARTS
eda = raw_eda.copy()
eda["Status"] = eda["Loan_Status"].map({1: "Approved", 0: "Not Approved"})

plt.figure(figsize=(6, 4))
ax = sns.countplot(x="Status", data=eda, palette=["#10b981", "#ef4444"])
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
plt.title("Target Distribution (Loan Status)")
save("01_target_distribution")

plt.figure(figsize=(6, 4))
sns.histplot(eda["ApplicantIncome"], bins=40, kde=True, color="#3b82f6")
plt.title("Applicant Income Distribution")
save("02_applicant_income_distribution")

plt.figure(figsize=(6, 4))
sns.histplot(eda["LoanAmount"].dropna(), bins=40, kde=True, color="#8b5cf6")
plt.title("Loan Amount Distribution")
save("03_loan_amount_distribution")

plt.figure(figsize=(6, 4))
sns.countplot(x="Credit_History", data=eda, color="#f59e0b")
plt.title("Credit History Distribution")
save("04_credit_history_distribution")

for i, (col, title) in enumerate([
        ("Credit_History", "Credit History vs Loan Status"),
        ("Property_Area", "Property Area vs Loan Status"),
        ("Education", "Education vs Loan Status"),
        ("Married", "Marital Status vs Loan Status"),
        ("Self_Employed", "Self Employed vs Loan Status"),
        ("Dependents", "Dependents vs Loan Status"),
        ("Gender", "Gender vs Loan Status")], start=5):
    plt.figure(figsize=(6, 4))
    sns.countplot(x=col, hue="Status", data=eda, palette=["#10b981", "#ef4444"])
    plt.title(title)
    save(f"{i:02d}_{col.lower()}_vs_status")

plt.figure(figsize=(6, 4))
sns.boxplot(x="Status", y="ApplicantIncome", data=eda, palette=["#10b981", "#ef4444"])
plt.title("Applicant Income by Loan Status")
save("12_income_boxplot")

plt.figure(figsize=(9, 7))
core = df[["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
           "Credit_History", "Dependents", "Loan_Status"]]
sns.heatmap(core.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap (core features)")
save("13_correlation_heatmap")

corr_t = pd.concat([X, y], axis=1).corr()["Loan_Status"].drop("Loan_Status").sort_values()
plt.figure(figsize=(8, 9))
corr_t.plot(kind="barh", color="#3b82f6")
plt.title("Feature Correlation with Loan Status")
save("14_correlation_with_target")

# ------------------------------------------------------------- 5. SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Step 5 - train {len(X_train)}, test {len(X_test)}")

# ------------------------------------------------ 6. LEAK-FREE PIPELINES
def make_pipe(clf):
    # SMOTE sits INSIDE the pipeline -> only ever applied to training folds
    return Pipeline([("scaler", StandardScaler()),
                     ("smote", SMOTE(random_state=SEED)),
                     ("clf", clf)])

# Two settings: BASELINE = the values suggested on the task page (overfits),
# TUNED = the values found by tune.py (small gap between train and test accuracy).
USE_TUNED = True
RF_PARAMS = dict(n_estimators=100, max_depth=3, min_samples_split=20, min_samples_leaf=3,
                 max_features=0.5) if USE_TUNED else dict(
                 n_estimators=150, max_depth=12, min_samples_split=5, min_samples_leaf=2)
GB_PARAMS = dict(n_estimators=150, learning_rate=0.01, max_depth=2, min_samples_leaf=15,
                 subsample=0.6) if USE_TUNED else dict(
                 n_estimators=150, learning_rate=0.1, max_depth=6, min_samples_split=5,
                 min_samples_leaf=2, subsample=0.8)
print("Using", "TUNED" if USE_TUNED else "BASELINE", "settings")

pipes = {
    "Random Forest": make_pipe(RandomForestClassifier(
        class_weight="balanced", random_state=SEED, n_jobs=-1, **RF_PARAMS)),
    "Gradient Boosting": make_pipe(GradientBoostingClassifier(
        random_state=SEED, **GB_PARAMS)),
}
for name, p in pipes.items():
    p.fit(X_train, y_train)

# ------------------------------------------------------------ 7. EVALUATE
rows, cv_rows = [], []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
for name, p in pipes.items():
    pred = p.predict(X_test)
    proba = p.predict_proba(X_test)[:, 1]
    rows.append({"Model": name,
                 "Train Accuracy": accuracy_score(y_train, p.predict(X_train)),
                 "Test Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1-Score": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, proba)})
    # 5-fold CV: SMOTE is re-fit inside every fold because it is in the pipeline
    cv = cross_validate(clone(p),
                        X_train, y_train, cv=skf, scoring=scoring, n_jobs=1)
    cv_rows.append({"Model": name, **{
        m.capitalize() + " (mean)": cv[f"test_{m}"].mean() for m in scoring},
        **{m.capitalize() + " (std)": cv[f"test_{m}"].std() for m in scoring}})
    print(f"\n{name}: confusion matrix\n", confusion_matrix(y_test, pred))

metrics = pd.DataFrame(rows).round(4)
cv_df = pd.DataFrame(cv_rows).round(4)
metrics.to_csv(f"{OUT_DIR}/metrics.csv", index=False)
cv_df.to_csv(f"{OUT_DIR}/cv_results.csv", index=False)
print("\n=== TEST METRICS ===\n", metrics.to_string(index=False))
print("\n=== 5-FOLD CV (SMOTE inside each fold) ===\n", cv_df.T.to_string())

# ------------------------------------------------------------- CHARTS
# ROC
plt.figure(figsize=(6, 5))
for name, p in pipes.items():
    fpr, tpr, _ = roc_curve(y_test, p.predict_proba(X_test)[:, 1])
    auc = roc_auc_score(y_test, p.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
plt.title("ROC Curves"); plt.legend()
save("15_roc_curves")

# Confusion matrices
for i, (name, p) in enumerate(pipes.items()):
    cm = confusion_matrix(y_test, p.predict(X_test))
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Approved", "Approved"],
                yticklabels=["Not Approved", "Approved"])
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    save(f"{16 + i}_confusion_matrix_{name.lower().replace(' ', '_')}")

# Feature importance (top 15)
for i, (name, p) in enumerate(pipes.items()):
    imp = pd.Series(p.named_steps["clf"].feature_importances_, index=FEATURES)
    imp.sort_values(ascending=False).head(15)[::-1].plot(kind="barh", figsize=(7, 6), color="#10b981")
    plt.title(f"Top 15 Feature Importance - {name}")
    save(f"{18 + i}_feature_importance_{name.lower().replace(' ', '_')}")

# Accuracy comparison
plt.figure(figsize=(6, 4))
ax = sns.barplot(x="Model", y="Test Accuracy", data=metrics, palette=["#3b82f6", "#10b981"])
for p_ in ax.patches:
    ax.annotate(f"{p_.get_height():.3f}", (p_.get_x() + p_.get_width() / 2, p_.get_height()),
                ha="center", va="bottom")
plt.ylim(0, 1); plt.title("Accuracy Comparison")
save("20_accuracy_comparison")

# Precision / Recall / F1
m = metrics.melt(id_vars="Model", value_vars=["Precision", "Recall", "F1-Score"])
plt.figure(figsize=(7, 4))
sns.barplot(x="variable", y="value", hue="Model", data=m)
plt.ylim(0, 1); plt.xlabel(""); plt.title("Precision / Recall / F1-Score")
save("21_precision_recall_f1")

# Training vs validation loss (Gradient Boosting, per boosting stage)
gb = pipes["Gradient Boosting"]
Xtr_s = gb.named_steps["scaler"].transform(X_train)
Xte_s = gb.named_steps["scaler"].transform(X_test)
clf = gb.named_steps["clf"]
tr_loss = [log_loss(y_train, p_) for p_ in clf.staged_predict_proba(Xtr_s)]
te_loss = [log_loss(y_test, p_) for p_ in clf.staged_predict_proba(Xte_s)]
plt.figure(figsize=(7, 4))
plt.plot(tr_loss, label="Training loss"); plt.plot(te_loss, label="Validation loss")
plt.xlabel("Boosting iteration"); plt.ylabel("Log loss")
plt.title("Training vs Validation Loss (Gradient Boosting)"); plt.legend()
save("22_training_vs_validation_loss")

# CV fold scores
cv_plot = []
for name, p in pipes.items():
    s = cross_validate(clone(p),
                       X_train, y_train, cv=skf, scoring="f1")["test_score"]
    for k, v in enumerate(s, 1):
        cv_plot.append({"Model": name, "Fold": k, "F1": v})
plt.figure(figsize=(7, 4))
sns.lineplot(x="Fold", y="F1", hue="Model", data=pd.DataFrame(cv_plot), marker="o")
plt.title("5-Fold Stratified CV F1 (SMOTE inside folds)")
save("23_cv_fold_scores")

# ------------------------------------------------------------- SAVE BEST
best = metrics.sort_values(["Test Accuracy", "F1-Score"], ascending=False).iloc[0]["Model"]
print(f"\nBest model: {best}")
joblib.dump(pipes[best], f"{MODEL_DIR}/model.joblib")                 # scaler + model
joblib.dump(pipes[best].named_steps["scaler"], f"{MODEL_DIR}/scaler.joblib")
joblib.dump(encoders, f"{MODEL_DIR}/encoders.joblib")
with open(f"{MODEL_DIR}/meta.json", "w") as f:
    json.dump({"features": FEATURES, "defaults": defaults, "best_model": best,
               "metrics": metrics[metrics.Model == best].iloc[0].to_dict()}, f, indent=2)
print("Done. Charts in outputs/charts, model in models/")
