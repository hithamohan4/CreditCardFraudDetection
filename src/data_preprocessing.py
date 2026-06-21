import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_merge_data(transactions_path, cc_info_path):
    """Loads transaction and credit card info, then merges them."""
    transactions = pd.read_csv(transactions_path)
    cc_info = pd.read_csv(cc_info_path)
    
    # Merging on user_id
    df = pd.merge(transactions, cc_info, on='user_id', how='left')
    return df

def preprocess_features(df):
    """Performs feature engineering and encoding."""
    # Convert transaction_time to datetime
    df['transaction_time'] = pd.to_datetime(df['transaction_time'])
    
    # Feature Engineering: Extract hour and day of week
    df['hour'] = df['transaction_time'].dt.hour
    df['day_of_week'] = df['transaction_time'].dt.dayofweek
    
    # Drop columns that aren't useful for the model
    cols_to_drop = ['transaction_id', 'user_id', 'card_number', 'transaction_time']
    df = df.drop(columns=cols_to_drop)
    
    # Encoding categorical variables
    encoders = {}
    categorical_cols = ['merchant_category', 'card_type', 'user_region']
    
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
        
    return df, encoders

def scale_features(X_train, X_test):
    """Scales numerical features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
