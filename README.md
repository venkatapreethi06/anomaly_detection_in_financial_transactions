# Financial Transaction Anomaly Detection

Anomaly detection app for financial transactions using Isolation Forest.

## Setup

```bash
pip install -r requirements.txt
```

## Training

Train the model on your transaction data:

```bash
python main.py
```

This loads `transactions_50k.csv`, trains an Isolation Forest, and saves:
- `isolation_forest_model.pkl`
- `scaler.pkl`
- `preprocessing_config.pkl`

## Run the Dashboard

```bash
streamlit run app/fraud_dashboard.py
```

Upload a CSV with the same schema as the training data. The app will:
- Detect anomalies
- Show metrics and charts
- Let you download results

## Expected CSV Columns

- `transaction_id`
- `timestamp` (ISO8601 format)
- `sender_account`, `receiver_account`
- `amount`
- `transaction_type`, `merchant_category`, `location`, `device_used`, `payment_channel`
- `fraud_type` (optional)
- `time_since_last_transaction`, `spending_deviation_score`, `velocity_score`, `geo_anomaly_score`
- `ip_address`, `device_hash` (dropped during preprocessing)
