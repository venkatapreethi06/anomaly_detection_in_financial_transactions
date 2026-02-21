import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_dummy_data(filename="transactions_50k.csv", n_rows=100):
    data = {
        "transaction_id": [f"TXN{i}" for i in range(n_rows)],
        "timestamp": [(datetime.now() - timedelta(minutes=i)).isoformat() for i in range(n_rows)],
        "sender_account": [f"ACC{random.randint(1000, 9999)}" for _ in range(n_rows)],
        "receiver_account": [f"ACC{random.randint(1000, 9999)}" for _ in range(n_rows)],
        "amount": [round(random.uniform(10, 10000), 2) for _ in range(n_rows)],
        "transaction_type": [random.choice(["TRANSFER", "PAYMENT", "CASH_OUT"]) for _ in range(n_rows)],
        "merchant_category": [random.choice(["RETAIL", "FOOD", "SERVICE", "TRAVEL"]) for _ in range(n_rows)],
        "location": [random.choice(["NY", "CA", "TX", "FL"]) for _ in range(n_rows)],
        "device_used": [random.choice(["MOBILE", "DESKTOP", "TABLET"]) for _ in range(n_rows)],
        "payment_channel": [random.choice(["APP", "WEB", "POS"]) for _ in range(n_rows)],
        "ip_address": [f"192.168.1.{random.randint(1, 255)}" for _ in range(n_rows)],
        "device_hash": [f"HASH{random.randint(1000, 9999)}" for _ in range(n_rows)],
        "fraud_type": [random.choice(["NONE", "PHISHING", "STOLEN"]) for _ in range(n_rows)],
        "is_fraud": [random.choice([0, 1]) for _ in range(n_rows)]
    }
    df = pd.DataFrame(data)
    df.to_csv(filename, index=False)
    print(f"Generated {filename} with {n_rows} rows.")

if __name__ == "__main__":
    generate_dummy_data()
