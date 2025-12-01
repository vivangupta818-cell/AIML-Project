# -*- coding: utf-8 -*-
"""
STEP 6: MACHINE LEARNING MODELING
Trains and evaluates ML models for AQI prediction
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def train_models(data_model, features):
    """Train and evaluate ML models"""
    print("\n" + "="*60)
    print("STEP 6: MACHINE LEARNING MODELING")
    print("="*60)
    
    # Prepare features and target
    X = data_model[features].values
    y = data_model["computed_aqi"].values
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Feature scaling
    print("\n--- Scaling features ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("Features scaled!")
    
    # ================================
    # LINEAR REGRESSION
    # ================================
    print("\n--- Training Linear Regression Model ---")
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    pred_lr = lr.predict(X_test_scaled)
    
    rmse_lr = np.sqrt(mean_squared_error(y_test, pred_lr))
    r2_lr = r2_score(y_test, pred_lr)
    
    print(f"Linear Regression Results:")
    print(f"  RMSE: {rmse_lr:.3f}")
    print(f"  R² Score: {r2_lr:.3f}")
    
    # ================================
    # RANDOM FOREST REGRESSOR
    # ================================
    print("\n--- Training Random Forest Regressor ---")
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    
    rmse_rf = np.sqrt(mean_squared_error(y_test, pred_rf))
    r2_rf = r2_score(y_test, pred_rf)
    
    print(f"Random Forest Results:")
    print(f"  RMSE: {rmse_rf:.3f}")
    print(f"  R² Score: {r2_rf:.3f}")
    
    return {
        'lr': {'model': lr, 'pred': pred_lr, 'rmse': rmse_lr, 'r2': r2_lr},
        'rf': {'model': rf, 'pred': pred_rf, 'rmse': rmse_rf, 'r2': r2_rf},
        'y_test': y_test,
        'features': features
    }

if __name__ == "__main__":
    # For testing
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    from 3_preprocessing import preprocess_data
    from 4_aqi_calculation import calculate_aqi
    from 5_post_eda import post_processing_eda
    
    data = load_datasets()
    data_model, features = preprocess_data(data)
    data_model = calculate_aqi(data_model, features)
    data_model = post_processing_eda(data_model, features)
    results = train_models(data_model, features)

