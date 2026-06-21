import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

def generate_data():
    """Generates synthetic credit card and transaction data."""
    np.random.seed(42)
    os.makedirs('data', exist_ok=True)

    # 1. Generate cc_info.csv
    num_users = 1000
    cc_info = pd.DataFrame({
        'user_id': range(1, num_users + 1),
        'card_number': [f'4532-{np.random.randint(1000, 9999)}-{np.random.randint(1000, 9999)}-{np.random.randint(1000, 9999)}' for _ in range(num_users)],
        'card_type': np.random.choice(['Visa', 'MasterCard', 'Amex'], num_users),
        'credit_limit': np.random.randint(5000, 50000, num_users),
        'user_age': np.random.randint(18, 80, num_users),
        'user_region': np.random.choice(['North', 'South', 'East', 'West', 'Central'], num_users)
    })
    cc_info.to_csv('data/cc_info.csv', index=False)
    print("Generated data/cc_info.csv")

    # 2. Generate transactions.csv
    num_transactions = 10000
    start_date = datetime(2023, 1, 1)
    
    transactions = pd.DataFrame({
        'transaction_id': range(1, num_transactions + 1),
        'user_id': np.random.randint(1, num_users + 1, num_transactions),
        'amount': np.random.uniform(5, 5000, num_transactions).round(2),
        'transaction_time': [start_date + timedelta(minutes=np.random.randint(0, 525600)) for _ in range(num_transactions)],
        'merchant_category': np.random.choice(['Online Retail', 'Grocery', 'Travel', 'Entertainment', 'Dining', 'Health'], num_transactions),
        'is_fraud': 0
    })

    # Introduce some fraud patterns
    # Higher amounts and specific categories/regions often correlate with fraud in synthetic sets
    fraud_indices = np.random.choice(transactions.index, size=int(num_transactions * 0.05), replace=False)
    transactions.loc[fraud_indices, 'is_fraud'] = 1
    
    # Make fraudulent transactions typically higher amount
    transactions.loc[fraud_indices, 'amount'] = transactions.loc[fraud_indices, 'amount'] * 1.5 + np.random.uniform(100, 500, len(fraud_indices))
    
    transactions.to_csv('data/transactions.csv', index=False)
    print("Generated data/transactions.csv")

if __name__ == "__main__":
    generate_data()
