# LoanDefend: Intelligent Loan Sanction Prediction System

A machine learning web application that predicts whether a loan application is likely to be **approved**, with a confidence score and a risk level. Built with scikit-learn, imbalanced-learn and Flask.

> Internship project **AI-ML-015** - Data Alcott Systems, AI & Machine Learning.

## Screenshots

| Single prediction | Approved result |
|---|---|
| ![Home](docs/home.png) | ![Approved](docs/result-approved.png) |

| Not approved result | Batch screening report |
|---|---|
| ![Not approved](docs/result-not-approved.png) | ![Batch report](docs/batch-report.png) |

## Features
- **Single prediction**: enter an applicant's details and get *Loan Approved / Not Approved*, the model's confidence and the approval probability.
- **Batch screening**: upload a CSV of applicants (or click *Try demo data*) and get a decision, risk level (Low / Medium / High) and confidence for every row. Filter, search and download the report as CSV.
- **Leak-free machine learning pipeline**: `StandardScaler -> SMOTE -> classifier`, so SMOTE only ever sees training data.
- **31 features** (11 original + 20 engineered), IQR outlier removal, 5-fold stratified cross-validation and randomised hyper-parameter tuning.

## How it works
![Flowchart](docs/flowchart.png)

1. Load the Loan Prediction Problem dataset (614 applications, 13 columns).
2. Impute missing values (median / mode), drop `Loan_ID`, remove outliers with the IQR rule (520 rows remain).
3. Engineer 20 extra features (income ratios, loan-to-income, EMI, credit-history interactions, ...).
4. Stratified 80/20 split (416 train / 104 test), then train Random Forest and Gradient Boosting.
5. Tune with randomised search (5-fold CV, ROC-AUC), evaluate, save the best model with `joblib`.
6. Serve the model through a Flask app.

![Architecture](docs/architecture.png)

## Results
Tuned **Random Forest** (selected model), evaluated on the held-out test set of 104 applications:

| Metric | Value |
|---|---|
| Accuracy | 0.8365 |
| Precision | 0.8235 |
| Recall | 0.9722 |
| F1-score | 0.8917 |
| ROC-AUC | 0.7882 |

5-fold stratified cross-validation: accuracy 0.8221 +/- 0.0337, F1 0.8806 +/- 0.0228, ROC-AUC 0.7999 +/- 0.0405.

Models built with the first (baseline) settings over-fitted (train accuracy 0.98 and 1.00 vs. test accuracy 0.81 and 0.78). Tuning reduced the train-test gap to about 1 percentage point for Random Forest and 3 for Gradient Boosting.

| ROC curves | Confusion matrix | Feature importance |
|---|---|---|
| ![ROC](docs/roc-curves.png) | ![CM](docs/confusion-matrix-rf.png) | ![FI](docs/feature-importance-rf.png) |

## Project structure
| File / folder | Purpose |
|---|---|
| `get_data.py` | downloads the dataset from OpenML into `data/loan_data.csv` |
| `train.py` | preprocessing, feature engineering, training, evaluation, 23 charts, saves the model |
| `tune.py` | randomised hyper-parameter search with cross-validation |
| `loan_features.py` | feature engineering shared by training and the web app |
| `app.py` | Flask application (routes `/`, `/batch`, `/demo`) |
| `templates/` | HTML pages |
| `models/` | saved model, scaler, encoders and metadata |
| `outputs/` | metric tables and charts |
| `docs/` | images used in this README |

## Run locally
```bash
git clone <this-repository-url>
cd LoanDefend
pip install -r requirements.txt

# only if the models/ and data/ folders are missing:
python get_data.py      # download the dataset
python train.py         # train, evaluate, save models and charts

python app.py           # open http://127.0.0.1:5000
```
On Windows you can also double-click `run.bat`.

### Batch file format
A CSV with the columns `Gender, Married, Dependents, Education, Self_Employed, ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term, Credit_History, Property_Area` (an optional `Loan_ID` column is kept in the report). Use **Download sample template** in the app to see an example.

## Dataset
Loan Prediction Problem dataset (OpenML data set 43595): https://api.openml.org/d/43595

## Limitations
- Small dataset (614 applications), so metrics are noisy; ROC-AUC is 0.788 on the test set.
- The model predicts past approval decisions, not actual repayment, and supports an officer instead of replacing one.
- `Gender` is an input attribute; a real lending system should be audited for fairness and avoid protected attributes.

## Author
**Bindhu J** - Data Alcott Systems internship, AI & Machine Learning (Project ID: AI-ML-015)
