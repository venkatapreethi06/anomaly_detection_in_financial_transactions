"""
Financial Transaction Anomaly Detection - Streamlit Dashboard
Upload CSV, run predictions, visualize results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import os
from sklearn.metrics import classification_report, confusion_matrix

from preprocessing import preprocess_for_inference

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = BASE_DIR # Models are in the same directory
MODEL_PATH = os.path.join(PROJECT_ROOT, "isolation_forest_model.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "scaler.pkl")
CONFIG_PATH = os.path.join(PROJECT_ROOT, "preprocessing_config.pkl")

# Page config
st.set_page_config(page_title="Fraud Detection", layout="wide")

st.title("Financial Transaction Anomaly Detection")
st.markdown("Upload a CSV of transactions to detect anomalies using Isolation Forest.")
st.markdown("---")

# Load artifacts
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            "Model not found. Run the training pipeline first:\n"
            "`python main.py`"
        )
        return None, None, None, None
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    config = joblib.load(CONFIG_PATH)
    encoders = config["encoders"]
    feature_columns = config["feature_columns"]
    return model, scaler, encoders, feature_columns

model, scaler, encoders, feature_columns = load_model()

if model is None:
    st.stop()

# File upload
uploaded_file = st.file_uploader("Upload Transactions CSV", type=["csv"])

if uploaded_file is not None:
    df_orig = pd.read_csv(uploaded_file)
    st.success(f"Loaded {len(df_orig)} transactions.")

    # Preprocess
    try:
        # Preprocessing modifies dataframe, so work on a copy for inference
        X = preprocess_for_inference(df_orig.copy(), encoders, feature_columns)
        X_scaled = scaler.transform(X)

        # Predict
        scores = model.decision_function(X_scaled)
        preds = model.predict(X_scaled)
        preds = np.where(preds == -1, 1, 0)

        df_orig["Anomaly_Score"] = np.abs(scores)
        df_orig["Predicted_Fraud"] = preds

        # Metrics
        total = len(df_orig)
        frauds = int(df_orig["Predicted_Fraud"].sum())
        
        st.info(f"Model Contamination: 5% ")
        
        st.markdown("---")

        # Charts row
        
        # Gauge chart only (Pie chart removed)
        gauge_val = float(df_orig["Anomaly_Score"].mean())
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=gauge_val,
                title={"text": "Average Risk Score"},
                gauge={
                    "axis": {"range": [0, 0.5]},
                    "bar": {"color": "#e74c3c"},
                    "threshold": {
                        "line": {"color": "orange", "width": 4},
                        "thickness": 0.75,
                        "value": 0.3,
                    },
                },
            )
        )
        st.plotly_chart(fig, use_container_width=True)

        # Account-level risk (if sender_account exists)
        if "sender_account" in df_orig.columns:
            st.subheader("Top Risky Sender Accounts")
            
            # Use the logic from main.py
            account_stats = (
                df_orig.groupby("sender_account")
                .agg(
                    total_transactions=("Predicted_Fraud", "count"),
                    fraud_transactions=("Predicted_Fraud", "sum")
                )
            )
            account_stats["fraud_percentage"] = (
                account_stats["fraud_transactions"] / account_stats["total_transactions"]
            ) * 100
            
            account_stats = account_stats.sort_values(
                by="fraud_percentage",
                ascending=False
            )
            
            st.dataframe(account_stats.head(10), use_container_width=True)

        # Receiver risk
        if "receiver_account" in df_orig.columns:
            st.subheader("Top Receiver Accounts with Most Anomalies")
            receiver_anomalies = (
                df_orig[df_orig["Predicted_Fraud"] == 1]
                .groupby("receiver_account")
                .size()
                .reset_index(name="fraud_transaction_count")
                .sort_values(by="fraud_transaction_count", ascending=False)
            )
            st.dataframe(receiver_anomalies.head(10), use_container_width=True)


        # Anomaly transactions table
        st.subheader("Flagged Transactions Details")
        fraud_df = df_orig[df_orig["Predicted_Fraud"] == 1]
        st.dataframe(fraud_df.head(50), use_container_width=True)

        # Download
        st.download_button(
            "Download Results (CSV)",
            data=df_orig.to_csv(index=False),
            file_name="anomaly_detection_results.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error(f"Preprocessing or prediction failed: {e}")
        st.exception(e)
