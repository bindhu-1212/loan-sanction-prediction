"""Downloads the Loan Prediction dataset from OpenML into data/loan_data.csv"""
import os
from sklearn.datasets import fetch_openml

base = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(base, "data"), exist_ok=True)

d = fetch_openml(data_id=43595, as_frame=True, parser="auto")
df = d.frame
for c in df.select_dtypes("category").columns:
    df[c] = df[c].astype(object)
for c in df.columns:      # remove quote marks from text values, e.g. 'Not Graduate' -> Not Graduate
    df[c] = df[c].map(lambda v: v.replace("'", "") if isinstance(v, str) else v)
if "Loan_ID" not in df.columns:
    df.insert(0, "Loan_ID", [f"LP{i:05d}" for i in range(len(df))])
print(df.shape)
print(df.columns.tolist())
print(df["Loan_Status"].value_counts())

out = os.path.join(base, "data", "loan_data.csv")
df.to_csv(out, index=False)
print("Saved:", out)
