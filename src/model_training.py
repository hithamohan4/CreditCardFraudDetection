import os
import joblib
import pandas as pd
from data_preprocessing import load_and_merge_data, preprocess_features
from model_trainer import ModelTrainer

"""
Main script to train the fraud detection model.
It loads the raw data, preprocesses it, trains multiple models,
and saves the best performing one along with necessary tools.
"""

def main():
    # Paths to the raw datasets
    transactions_path = 'data/transactions.csv'
    cc_info_path = 'data/cc_info.csv'
    
    print("Step 1: Loading and merging data...")
    df = load_and_merge_data(transactions_path, cc_info_path)
    
    print("Step 2: Preprocessing features and handling categorical encoding...")
    df_processed, encoders = preprocess_features(df)
    
    # Target column is 'is_fraud'
    target_col = 'is_fraud'
    
    # Initialize the ModelTrainer which handles scaling and imbalanced data
    trainer = ModelTrainer(df_processed, target_col=target_col)
    
    print("Step 3: Training models (Logistic Regression, Random Forest, XGBoost)...")
    trainer.train_and_evaluate()
    
    print("Step 4: Saving the best model and scaler to the 'models' folder...")
    trainer.save_best_model()
    
    # Save the label encoders for categorical features
    joblib.dump(encoders, 'models/encoders.pkl')
    print("Encoders saved successfully. Training complete!")

if __name__ == "__main__":
    # Ensure the models directory exists for saving artifacts
    os.makedirs('models', exist_ok=True)
    main()
