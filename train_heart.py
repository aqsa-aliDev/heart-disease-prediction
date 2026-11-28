"""Train the heart disease model and export safe artifacts for the Streamlit app.

Outputs
-------
heart_model.joblib   fitted scikit-learn Pipeline (model only, no raw data inside)
heart_model.sha256   SHA-256 fingerprint the app checks before loading the model
metrics.json         held-out test metrics, confusion matrix, feature importances
heart_clean.csv      cleaned dataset (plain CSV, safe to read)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "HeartDisease"
EXPECTED_FEATURES = [
    "Age", "Sex", "ChestPainType", "RestingBP", "Cholesterol", "FastingBS",
    "RestingECG", "MaxHR", "ExerciseAngina", "Oldpeak", "ST_Slope",
]
# In this dataset a value of 0 for these columns means "not measured", not a real reading.
ZERO_MEANS_MISSING = ["Cholesterol", "RestingBP"]

# ---------------------------------------------------------------- load & validate
csv_path = next((p for p in (Path("heart.csv"), Path("heart")) if p.is_file()), None)
if csv_path is None:
    raise SystemExit("Could not find heart.csv in this folder. Download it from Kaggle first.")

df = pd.read_csv(csv_path)
missing_cols = [c for c in EXPECTED_FEATURES + [TARGET] if c not in df.columns]
if missing_cols:
    raise SystemExit(f"Dataset is missing expected columns: {missing_cols}")
if not set(df[TARGET].dropna().unique()) <= {0, 1}:
    raise SystemExit(f"{TARGET} must contain only 0 and 1.")

print("=== DATA INSPECTION & CLEANING ===")
print("Shape:", df.shape)
print("Duplicates before cleaning:", int(df.duplicated().sum()))
print("Missing values:\n", df.isna().sum())

n_raw = len(df)
df_clean = df[EXPECTED_FEATURES + [TARGET]].drop_duplicates().dropna(subset=[TARGET]).copy()
n_duplicates_removed = n_raw - len(df_clean)

for col in ZERO_MEANS_MISSING:
    zeros = int((df_clean[col] == 0).sum())
    print(f"{col}: {zeros} zero values treated as 'not measured'")
    df_clean[col] = df_clean[col].replace(0, np.nan)

X = df_clean[EXPECTED_FEATURES]
y = df_clean[TARGET].astype(int)
num_cols = X.select_dtypes(include="number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()

# ---------------------------------------------------------------- pipeline
# Imputation lives inside the pipeline so test data never influences the fill values.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ]
)
model = Pipeline(
    steps=[
        ("prep", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
model.fit(X_train, y_train)

# ---------------------------------------------------------------- evaluate (held-out only)
y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
cv_scores = cross_val_score(
    model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), scoring="accuracy"
)

print("\n=== MODEL EVALUATION (held-out test set) ===")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"5-fold CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
print("Confusion matrix:\n", cm)
print(classification_report(y_test, y_pred, zero_division=0))

# Sum one-hot columns back to the original feature they came from.
names = model.named_steps["prep"].get_feature_names_out()
raw_importance = model.named_steps["clf"].feature_importances_
importances: dict[str, float] = {}
for name, value in zip(names, raw_importance):
    base = name.split("__", 1)[1]
    origin = next((c for c in cat_cols if base.startswith(c + "_")), base)
    importances[origin] = importances.get(origin, 0.0) + float(value)

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "f1": float(f1_score(y_test, y_pred, zero_division=0)),
    "cv_mean": float(cv_scores.mean()),
    "cv_std": float(cv_scores.std()),
    "confusion_matrix": cm.tolist(),
    "importances": dict(sorted(importances.items(), key=lambda kv: kv[1], reverse=True)),
    "n_records": int(len(df_clean)),
    "n_duplicates_removed": int(n_duplicates_removed),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "class_counts": {"0": int((y == 0).sum()), "1": int((y == 1).sum())},
    "sklearn_version": sklearn.__version__,
}

# ---------------------------------------------------------------- save artifacts
joblib.dump({"model": model, "feature_cols": EXPECTED_FEATURES}, "heart_model.joblib")
digest = hashlib.sha256(Path("heart_model.joblib").read_bytes()).hexdigest()
Path("heart_model.sha256").write_text(digest + "\n", encoding="utf-8")
Path("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
df_clean.to_csv("heart_clean.csv", index=False)

print("\nSaved: heart_model.joblib, heart_model.sha256, metrics.json, heart_clean.csv")
print("Model SHA-256:", digest)
print("Tip: put this hash in .streamlit/secrets.toml as MODEL_SHA256 for stronger protection.")