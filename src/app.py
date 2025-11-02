# src/app.py
import streamlit as st
import pandas as pd
import os
from predict_model import predict_ckd, trained_columns, categorical_cols  # will raise if model missing

st.set_page_config(page_title="CKD Predictor", layout="centered", page_icon="🩺")
st.title("🩺 Chronic Kidney Disease Predictor")

st.markdown(
    """
Enter patient details below to get a CKD probability and a decision (CKD or NOT CKD).
You can either fill the manual form for one patient or upload a CSV file with rows matching feature names.
"""
)

# Sidebar with quick info
with st.sidebar:
    st.header("How to use")
    st.write("- Manual input: fill fields and click Predict.")
    st.write("- Batch input: upload CSV where columns match training features.")
    st.write("Trained feature columns (example subset):")
    # show up to 20 features to avoid overflow
    cols_preview = trained_columns[:20] if len(trained_columns) > 20 else trained_columns
    st.write(cols_preview)

st.subheader("1) Choose input mode")
mode = st.radio("Mode", ("Manual single patient", "Upload CSV (batch)"))

if mode == "Manual single patient":
    st.subheader("Manual Input")
    # create inputs dynamically based on trained_columns (excluding 'class' if exists)
    inputs = {}
    for col in trained_columns:
        if col == 'class':
            continue
        if col in categorical_cols:
            # text input for categorical
            inputs[col] = st.text_input(col, value="")
        else:
            # numeric input
            try:
                inputs[col] = st.number_input(col, value=0.0)
            except Exception:
                inputs[col] = st.text_input(col, value="")

    if st.button("Predict"):
        # build dict
        patient_data = {k: v for k, v in inputs.items()}
        result = predict_ckd(patient_data)
        prob = result["probability"] * 100
        threshold_pct = result["threshold"] * 100
        st.metric("CKD probability", f"{prob:.2f}%")
        st.write(f"Decision threshold: {threshold_pct:.2f}%")
        if result["label"] == "CKD":
            st.error("🔴 Patient classified as: CKD")
        else:
            st.success("✅ Patient classified as: NOT CKD")
        st.json(result)

else:
    st.subheader("Batch upload")
    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.write("Preview of uploaded file:")
        st.dataframe(df.head())

        if st.button("Predict batch"):
            # for each row, call predict_ckd
            results = []
            for _, row in df.iterrows():
                row_dict = row.to_dict()
                res = predict_ckd(row_dict)
                results.append({**row_dict, **res})
            out_df = pd.DataFrame(results)
            st.write("Prediction results:")
            st.dataframe(out_df)
            # allow download
            csv = out_df.to_csv(index=False).encode()
            st.download_button("Download results as CSV", data=csv, file_name="ckd_predictions.csv")

st.markdown("---")
st.write("Model artifacts are loaded from `models/` — if you retrain the model, restart this app.")
