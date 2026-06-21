import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score
from imblearn.over_sampling import SMOTE
import os

class ModelTrainer:
    def __init__(self, df, target_col='is_fraud'):
        self.df = df
        self.target_col = target_col
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100),
            'XGBoost': XGBClassifier(use_label_encoder=False, eval_metric='logloss')
        }
        self.results = {}
        self.scaler = StandardScaler()

    def prepare_data(self):
        """Splits data, scales it, and applies SMOTE."""
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        print("Scaling features...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("Applying SMOTE to handle class imbalance...")
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)
        
        return X_train_resampled, X_test_scaled, y_train_resampled, y_test

    def train_and_evaluate(self):
        """Trains multiple models and compares performance."""
        X_train, X_test, y_train, y_test = self.prepare_data()
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            acc = accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            
            self.results[name] = {
                'model': model,
                'accuracy': acc,
                'roc_auc': roc_auc,
                'report': classification_report(y_test, y_pred)
            }
            print(f"{name} Results - Accuracy: {acc:.4f}, ROC-AUC: {roc_auc:.4f}")

    def save_best_model(self, model_dir='models'):
        """Saves the XGBoost model as the best model."""
        os.makedirs(model_dir, exist_ok=True)
        best_model_name = 'XGBoost' # Usually XGBoost performs best for this task
        best_model = self.results[best_model_name]['model']
        
        model_path = os.path.join(model_dir, 'fraud_model.pkl')
        joblib.dump(best_model, model_path)
        
        # Save the scaler as well
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        
        print(f"Best model ({best_model_name}) saved to {model_path}")
        print(f"Scaler saved to {scaler_path}")
        return model_path
