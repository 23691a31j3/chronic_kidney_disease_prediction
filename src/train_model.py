# src/train_model.py
import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_curve, roc_auc_score

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(BASE_DIR, ".."))
DATA_CANDIDATES = [
    os.path.join(ROOT, "dataset", "kidney_disease.csv"),
    os.path.join(ROOT, "dataset", "kidney_disease.xls"),
    os.path.join(ROOT, "dataset", "kidney_disease.xlsx"),
]
MODEL_DIR = os.path.join(ROOT, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

# --- Load dataset (supports csv / xls / xlsx) ---
def load_dataset():
    for p in DATA_CANDIDATES:
        if os.path.exists(p):
            print(f"📂 Loading dataset from: {p}")
            if p.lower().endswith(".csv"):
                return pd.read_csv(p)
            elif p.lower().endswith(".xls"):
                # xlrd required
                return pd.read_excel(p, engine="xlrd")
            else:
                # xlsx
                return pd.read_excel(p, engine="openpyxl")
    raise FileNotFoundError("Dataset not found. Place kidney_disease.csv/.xls/.xlsx in dataset/")

df = load_dataset()

# --- Basic cleanup from your original script (keeps logic) ---
if 'id' in df.columns:
    df = df.drop(columns='id')

df.columns = df.columns.str.strip().str.lower()

if 'dm' in df.columns:
    df['dm'] = df['dm'].replace({' yes': 'yes', '\tyes': 'yes', '\tno': 'no'})
if 'cad' in df.columns:
    df['cad'] = df['cad'].replace({'\tno': 'no'})
if 'classification' in df.columns:
    df['class'] = df['classification'].replace({'ckd\t': 'ckd', 'ckd': 'ckd', 'notckd': 'notckd'})
    df = df.drop(columns='classification')
elif 'class' in df.columns:
    df['class'] = df['class'].replace({'ckd\t': 'ckd'})

if 'class' not in df.columns:
    raise ValueError("Expected target column named 'class' or 'classification' in dataset.")

df['class'] = df['class'].map({'ckd': 1, 'notckd': 0})
# numeric conversions
for col in ['pcv', 'wc', 'rc']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# detect categorical/numeric
cat_cols = [col for col in df.columns if df[col].dtype == 'object']
num_cols = [col for col in df.columns if df[col].dtype in ['float64', 'int64'] and col != 'class']

# fill missing
for col in num_cols:
    df[col].fillna(df[col].median(), inplace=True)
for col in cat_cols:
    if not df[col].mode().empty:
        df[col].fillna(df[col].mode()[0], inplace=True)
    else:
        df[col].fillna("missing", inplace=True)

# features & labels
X = df.drop('class', axis=1)
y = df['class']

# label encode categorical features (fit on whole df)
le_dict = {}
for col in cat_cols:
    le = LabelEncoder()
    # cast to str to prevent issues (e.g. floats)
    X[col] = X[col].astype(str)
    le.fit(X[col].unique())
    X[col] = le.transform(X[col])
    le_dict[col] = le
    print(f"Encoded '{col}' -> classes: {le.classes_}")

# train/test split (stratify if possible)
try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
except Exception:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train_scaled, y_train)

# save artifacts
joblib.dump(model, os.path.join(MODEL_DIR, "best_kidney_model.pkl"))
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(le_dict, os.path.join(MODEL_DIR, "label_encoders.pkl"))
joblib.dump(cat_cols, os.path.join(MODEL_DIR, "categorical_cols.pkl"))
joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "trained_columns.pkl"))

# evaluation + threshold
y_probs = model.predict_proba(X_test_scaled)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_probs)
J = tpr - fpr
ix = np.argmax(J)
best_threshold = float(thresholds[ix])
auc = roc_auc_score(y_test, y_probs)
y_pred_opt = (y_probs >= best_threshold).astype(int)

print("\n===== Model Evaluation =====")
print(f"Accuracy: {accuracy_score(y_test, y_pred_opt):.3f}")
print(f"F1 Score: {f1_score(y_test, y_pred_opt):.3f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_opt))
print(f"AUC: {auc:.3f}")
print(f"Optimal threshold: {best_threshold:.4f} ({best_threshold*100:.2f}%)")

joblib.dump(best_threshold, os.path.join(MODEL_DIR, "best_threshold.pkl"))

# save ROC plot
plt.figure()
plt.plot(fpr, tpr, label=f"ROC (AUC={auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle='--', alpha=0.5)
plt.axvline(x=best_threshold, color='r', linestyle='--', label=f"Threshold={best_threshold:.2f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (Optimal Threshold)")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(MODEL_DIR, "roc_curve.png"), dpi=150)
plt.close()

print(f"\nArtifacts saved to: {MODEL_DIR}")
