import pandas as pd  # For data manipulation
import numpy as np  # For numerical operations
from sklearn.preprocessing import LabelEncoder, StandardScaler  # For encoding & scaling
from sklearn.ensemble import IsolationForest  # Isolation Forest algorithm
from sklearn.metrics import classification_report, confusion_matrix  # Evaluation metrics
import joblib  # For saving trained model
import os

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA_FILE = "transactions_50k.csv"

if not os.path.exists(DATA_FILE):
    print(f"Error: {DATA_FILE} not found. Please run generate_dummy_data.py first.")
    # Assuming running in an environment where we can exit or just stop. 
    # For a script, exit(1) is fine.
    exit(1)

df = pd.read_csv(DATA_FILE)
# Load transaction dataset into pandas DataFrame

print("Original Dataset Shape:", df.shape)

n_sample = min(100000, len(df))
df = df.sample(n=n_sample, random_state=42)
# Randomly sample 100,000 rows for faster training (useful for large datasets)

print("Sampled Dataset Shape:", df.shape)

# --------------------------------------------------
# 2. FIX TIMESTAMP ISSUE
# --------------------------------------------------

if "timestamp" in df.columns:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        format="ISO8601",
        errors="coerce"
    )
    # Convert timestamp column into datetime format
    # If conversion fails, value becomes NaT (Not a Time)

    df = df.dropna(subset=["timestamp"])
    # Remove rows where timestamp conversion failed


    # --------------------------------------------------
    # 3. EXTRACT TIME FEATURES
    # --------------------------------------------------

    df["hour"] = df["timestamp"].dt.hour
    # Extract hour of transaction

    df["day"] = df["timestamp"].dt.day
    # Extract day of month

    df["month"] = df["timestamp"].dt.month
    # Extract month
else:
    print("Warning: timestamp column missing.")


df = df.drop(columns=[
    "transaction_id",
    "timestamp",
    "ip_address",
    "device_hash"
], errors='ignore')
# Drop columns not useful for ML training


# --------------------------------------------------
# 4. HANDLE CATEGORICAL FEATURES
# --------------------------------------------------

categorical_cols = [
    "sender_account",
    "receiver_account",
    "transaction_type",
    "merchant_category",
    "location",
    "device_used",
    "payment_channel",
    "fraud_type"
]

encoders = {} # Dictionary to store encoders for the dashboard
for col in categorical_cols:
    if col in df.columns:
        le = LabelEncoder()
        # Ensure we fit only on strings
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        # Convert categorical text values into numeric labels

# --------------------------------------------------
# 5. HANDLE MISSING VALUES
# --------------------------------------------------

# Fill only numeric columns with median
numeric_cols = df.select_dtypes(include=[np.number]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())


# --------------------------------------------------
# 6. SEPARATE FEATURES
# --------------------------------------------------

if "is_fraud" in df.columns:
    X = df.drop("is_fraud", axis=1)
    # Features for model training

    y = df["is_fraud"]
    # Actual fraud labels (if available)
else:
    X = df
    y = None
    
# Store feature columns for consistent prediction later
feature_columns = list(X.columns)

# --------------------------------------------------
# 7. SCALE FEATURES
# --------------------------------------------------

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Standardize features (mean=0, std=1)
# Required for stable model performance


# --------------------------------------------------
# 8. TRAIN ISOLATION FOREST
# --------------------------------------------------

model = IsolationForest(
    n_estimators=100,  # Number of trees
    contamination=0.05,  # Assume 5% fraud transactions
    random_state=42,
    n_jobs=-1  # Use all CPU cores
)

model.fit(X_scaled)
# Train Isolation Forest model


# --------------------------------------------------
# 9. PREDICT FRAUD
# --------------------------------------------------

scores = model.decision_function(X_scaled)
# Calculate anomaly score for each transaction
# Lower score = more anomalous

predictions = model.predict(X_scaled)
# Predict anomalies (-1 = anomaly, 1 = normal)

predictions = np.where(predictions == -1, 1, 0)
# Convert: -1 → 1 (fraud), 1 → 0 (normal)

df["predicted_fraud"] = predictions
# Add prediction column to DataFrame


# --------------------------------------------------
# 10. DISPLAY THRESHOLD
# --------------------------------------------------

threshold = np.percentile(scores, 5)
# 5th percentile score used as anomaly threshold
# Bottom 5% transactions are considered fraud

print("\nAnomaly Threshold:", round(threshold, 4))

# --------------------------------------------------
# 11. EVALUATION (IF LABEL AVAILABLE)
# --------------------------------------------------

if y is not None:
    print("\nConfusion Matrix:")
    print(confusion_matrix(y, predictions))
    # Compare actual vs predicted labels

    print("\nClassification Report:")
    print(classification_report(y, predictions))
    # Show precision, recall, F1-score

# --------------------------------------------------
# 12. SENDER ACCOUNTS WITH ANOMALIES
# --------------------------------------------------

# We need the original categorical values for reporting if possible, 
# but they are encoded now. The original dataframe was overwritten.
# However, we can use the inverse_transform from our encoders if needed,
# or just reload the raw data for reporting.
# Relaoding for reporting is cleaner.

df_report = pd.read_csv(DATA_FILE)
# Select only the rows that were sampled
df_report = df_report.loc[X.index]
df_report["predicted_fraud"] = predictions

if "predicted_fraud" in df_report.columns and "sender_account" in df_report.columns:
    sender_anomalies = (
        df_report[df_report["predicted_fraud"] == 1]
        .groupby("sender_account")
        .size()
        .reset_index(name="fraud_transaction_count")
        .sort_values(by="fraud_transaction_count", ascending=False)
    )
    # Count fraud transactions per sender account

    print("\nTop Sender Accounts with Most Anomalies:")
    print(sender_anomalies.head(10))

# --------------------------------------------------
# 13. RECEIVER ACCOUNTS WITH ANOMALIES
# --------------------------------------------------

if "predicted_fraud" in df_report.columns and "receiver_account" in df_report.columns:
    receiver_anomalies = (
        df_report[df_report["predicted_fraud"] == 1]
        .groupby("receiver_account")
        .size()
        .reset_index(name="fraud_transaction_count")
        .sort_values(by="fraud_transaction_count", ascending=False)
    )
    # Count fraud transactions per receiver account

    print("\nTop Receiver Accounts with Most Anomalies:")
    print(receiver_anomalies.head(10))

# --------------------------------------------------
# 14. FRAUD PERCENTAGE PER SENDER ACCOUNT
# --------------------------------------------------

if "predicted_fraud" in df_report.columns and "sender_account" in df_report.columns:
    account_stats = (
        df_report.groupby("sender_account")
        .agg(
            total_transactions=("predicted_fraud", "count"),
            fraud_transactions=("predicted_fraud", "sum")
        )
    )
    # Calculate total and fraud transactions per sender

    account_stats["fraud_percentage"] = (
                                                account_stats["fraud_transactions"] /
                                                account_stats["total_transactions"]
                                        ) * 100
    # Calculate fraud percentage

    account_stats = account_stats.sort_values(
        by="fraud_percentage",
        ascending=False
    )

    print("\nTop Risky Sender Accounts (High Fraud %):")
    print(account_stats.head(10))


# --------------------------------------------------
# 16. COMPARE ASSUMED VS ACTUAL FRAUD RATE
# --------------------------------------------------

total_transactions = len(df)

# Assumed anomaly rate from model
assumed_contamination = 0.05
assumed_anomalies = int(assumed_contamination * total_transactions)

# Predicted fraud count
predicted_anomalies = df["predicted_fraud"].sum()

print("\n===== FRAUD RATE COMPARISON =====")
print(f"Total Transactions: {total_transactions}")
print(f"Assumed Anomaly Rate: {assumed_contamination * 100}%")
print(f"Assumed Anomalies (5% of total): {assumed_anomalies}")
print(f"Predicted Anomalies: {predicted_anomalies}")

if y is not None:
    actual_fraud = y.sum()
    actual_fraud_rate = (actual_fraud / total_transactions) * 100

    print(f"\nActual Fraud Cases: {actual_fraud}")
    print(f"Actual Fraud Rate: {actual_fraud_rate:.3f}%")

    print("\n===== PERFORMANCE SUMMARY =====")
    
    # Check if confusion matrix can be computed (need 2 classes even if one is empty in predictions)
    try:
        cm = confusion_matrix(y, predictions)
        # Confusion matrix formatting could vary if only one class is present in true or pred
        # Standard binary CM is 2x2.
        
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            print(f"Correctly Detected Fraud (TP): {tp}")
            print(f"Missed Fraud (FN): {fn}")
            print(f"False Positives (FP): {fp}")
            print(f"True Negatives (TN): {tn}")
        else:
            print("Confusion Matrix:")
            print(cm)
            print("Note: Matrix size is not 2x2 (possibly because one class is missing in targets/predictions)")

    except Exception as e:
        print(f"Could not calculate detailed performance summary: {e}")


# --------------------------------------------------
# 15. SAVE MODEL
# --------------------------------------------------

joblib.dump(model, "isolation_forest_model.pkl")
# Save trained Isolation Forest model

joblib.dump(scaler, "scaler.pkl")
# Save scaler for future prediction use

# Save preprocessing config for dashboard
joblib.dump(
    {"encoders": encoders, "feature_columns": feature_columns},
    "preprocessing_config.pkl",
)


print("\nModel training complete and saved successfully!")
print("Run the dashboard: streamlit run fraud_dashboard.py")
