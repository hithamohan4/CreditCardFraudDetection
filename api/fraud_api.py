from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
from datetime import datetime

app = Flask(__name__)

# Load model, scaler, and encoders
MODEL_PATH = 'models/fraud_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
ENCODERS_PATH = 'models/encoders.pkl'

# Add comments for clarity
# This API serves as a backend for predicting credit card fraud
try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoders = joblib.load(ENCODERS_PATH)
    print("Model and preprocessing tools loaded successfully.")
except Exception as e:
    print(f"Error loading model artifacts: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    """
    Expects JSON data with the following fields:
    - amount
    - merchant_category
    - credit_limit
    - user_age
    - user_region
    - card_type
    - transaction_time (YYYY-MM-DD HH:MM:SS)
    """
    try:
        data = request.get_json()
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Feature Engineering: Extract hour and day of week
        dt = pd.to_datetime(df['transaction_time']).iloc[0]
        df['hour'] = dt.hour
        df['day_of_week'] = dt.dayofweek
        
        # Drop transaction_time
        df = df.drop(columns=['transaction_time'])
        
        # Encoding categorical variables
        categorical_cols = ['merchant_category', 'card_type', 'user_region']
        for col in categorical_cols:
            if col in encoders:
                # Handle unseen labels by defaulting to the first class if necessary
                # or just transform as usual.
                try:
                    df[col] = encoders[col].transform(df[col])
                except ValueError:
                    df[col] = 0 # Default fallback
        
        # Ensure column order matches training
        feature_order = ['amount', 'merchant_category', 'credit_limit', 'user_age', 'user_region', 'card_type', 'hour', 'day_of_week']
        df = df[feature_order]
        
        # Scaling
        X_scaled = scaler.transform(df)
        
        # Prediction
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1]
        
        result = {
            'is_fraud': int(prediction),
            'fraud_probability': float(probability)
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
