

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# Paths relative to project root
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(PROJECT_ROOT, "preprocessing_config.pkl")

CATEGORICAL_COLUMNS = [
    "sender_account",
    "receiver_account",
    "transaction_type",
    "merchant_category",
    "location",
    "device_used",
    "payment_channel",
    "fraud_type",
]

DROP_COLUMNS = [
    "transaction_id",
    "timestamp",
    "ip_address",
    "device_hash",
]


def _encode_categorical(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    """Apply saved LabelEncoders to categorical columns. Handles unseen categories."""
    df = df.copy()
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            continue
        le = encoders.get(col)
        if le is None:
            continue
            
        # Create a mapping dictionary for faster and safer transformation
        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        
        # Convert to string to match training format
        values = df[col].astype(str)
        
        # Map values. If a value is not in mapping (unseen), assign -1
        # Use .map() which is faster than apply()
        df[col] = values.map(mapping).fillna(-1).astype(int)
        
    return df


def preprocess_for_training(df: pd.DataFrame) -> tuple[pd.DataFrame, object, dict, list]:
    """
    Preprocess dataframe for model training.
    Returns: (feature_df, target_series_or_None, encoders_dict, feature_columns)
    """
    df = df.copy()

    # Timestamp
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
        df = df.dropna(subset=["timestamp"])
        df["hour"] = df["timestamp"].dt.hour
        df["day"] = df["timestamp"].dt.day
        df["month"] = df["timestamp"].dt.month

    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns])

    # Target (extract before encoding alters types)
    if "is_fraud" in df.columns:
        y = ((df["is_fraud"] == True) | (df["is_fraud"] == "True") | (df["is_fraud"] == 1)).astype(int)
    else:
        y = None

    # Encode categorical
    encoders = {}
    for col in CATEGORICAL_COLUMNS:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le

    # Fill missing
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Feature columns (exclude target)
    if "is_fraud" in df.columns:
        feature_columns = [c for c in df.columns if c != "is_fraud"]
    else:
        feature_columns = list(df.columns)

    X = df[feature_columns].copy()
    return X, y, encoders, feature_columns


def preprocess_for_inference(
    df: pd.DataFrame,
    encoders: dict,
    feature_columns: list,
) -> pd.DataFrame:
    """
    Preprocess dataframe for prediction. Uses saved encoders and feature order.
    """
    df = df.copy()

    # 1. Timestamp Processing matching training logic
    if "timestamp" in df.columns:
        # Using coerce means invalid timestamps become NaT
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601", errors="coerce")
        
        # In inference, we can't drop rows ideally, but we need the features.
        # If timestamp is missing, we fill with median values from TRAINING if possible, or 0.
        # Here we extract features, and fill NaNs later.
        df["hour"] = df["timestamp"].dt.hour
        df["day"] = df["timestamp"].dt.day
        df["month"] = df["timestamp"].dt.month

    # 2. Drop unique/unused columns matching training logic
    # Ensure we use the same list as training
    drop_cols = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=drop_cols)

    # 3. Encode categorical columns matching training logic
    # Our improved _encode_categorical handles unseen values by mapping to -1
    df = _encode_categorical(df, encoders)

    # 4. Handle Missing Values
    # In training: df.fillna(df.median(numeric_only=True), inplace=True)
    # In inference: we don't have training medians available here easily unless passed.
    # We will fill with 0 for now as a safe fallback, or basic median of current batch.
    # Ideally should use training medians.
    # For now, filling with 0 is safer than current batch median which might be biased.
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0) # Simple fallback

    # 5. Align Columns with Training
    # Add missing columns (with 0)
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
            
    # Select only feature columns in correct order
    X = df[feature_columns].copy()
    
    # Final check for NaNs (e.g. from new columns)
    X = X.fillna(0)
    
    return X


def load_preprocessing_config() -> tuple[dict, list]:
    """Load encoders and feature_columns from disk."""
    config = joblib.load(CONFIG_PATH)
    return config["encoders"], config["feature_columns"]
