# src/predict_model.py
import os
import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.normpath(os.path.join(BASE_DIR, "..", "models"))

MODEL_PATH = os.path.join(MODEL_DIR, "best_kidney_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
LE_PATH = os.path.join(MODEL_DIR, "label_encoders.pkl")
CAT_COLS_PATH = os.path.join(MODEL_DIR, "categorical_cols.pkl")
TRAINED_COLS_PATH = os.path.join(MODEL_DIR, "trained_columns.pkl")
THRESHOLD_PATH = os.path.join(MODEL_DIR, "best_threshold.pkl")

# load artifacts
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model not found. Run train_model.py first.")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
le_dict = joblib.load(LE_PATH)
categorical_cols = joblib.load(CAT_COLS_PATH)
trained_columns = joblib.load(TRAINED_COLS_PATH)
best_threshold = float(joblib.load(THRESHOLD_PATH))


def _safe_label_transform(col, val):
    """Transform a single categorical value to encoder integer safely.
       If unseen, fall back to most frequent class (first stored in classes_)."""
    le = le_dict.get(col)
    if le is None:
        return val
    vstr = str(val)
    if vstr in le.classes_:
        return int(le.transform([vstr])[0])
    else:
        # fallback to first class (most frequent from training)
        fallback = int(le.transform([le.classes_[0]])[0])
        return fallback


def predict_ckd(patient_data: dict):
    """
    patient_data: dict mapping feature -> value (strings or numbers)
    Returns: dict with {probability, threshold, label}
    """
    df = pd.DataFrame([patient_data])
    # ensure all trained columns exist (fill missing with NaN)
    df = df.reindex(columns=trained_columns, fill_value=np.nan)

    # handle categorical columns
    for col in categorical_cols:
        if col in df.columns:
            # map to string and fill missing with first class fallback if necessary
            if df[col].isnull().any():
                le = le_dict.get(col)
                if le is not None and len(le.classes_) > 0:
                    df[col].fillna(le.classes_[0], inplace=True)
                else:
                    df[col].fillna("missing", inplace=True)
            # transform values safely
            df[col] = df[col].astype(str).apply(lambda v: _safe_label_transform(col, v))
    # numeric columns -> coerce to numeric and fill NaN with median-like 0 (scaler will handle)
    for col in df.columns:
        if col not in categorical_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # scale and predict
    X_scaled = scaler.transform(df)
    prob = float(model.predict_proba(X_scaled)[0][1])
    label = "CKD" if prob >= best_threshold else "NOT_CKD"
    return {"probability": prob, "threshold": best_threshold, "label": label}
