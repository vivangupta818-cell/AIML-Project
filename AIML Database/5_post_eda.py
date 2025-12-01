# -*- coding: utf-8 -*-
"""
STEP 5: EXPLORATORY DATA ANALYSIS (POST-PROCESSING)
Performs correlation analysis after preprocessing
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def post_processing_eda(data_model, features):
    """Perform exploratory data analysis after preprocessing"""
    print("\n" + "="*60)
    print("STEP 5: EXPLORATORY DATA ANALYSIS (POST-PROCESSING)")
    print("="*60)
    
    # Correlation analysis
    print("\n--- Computing correlation matrix ---")
    corr = data_model[features + ["computed_aqi"]].corr()
    print("Correlation matrix computed!")
    
    # Save correlation matrix to CSV
    corr.to_csv(f"{RESULT_DIR}/correlation_matrix.csv")
    print(f"Correlation matrix saved to {RESULT_DIR}/correlation_matrix.csv")
    
    # Create and save heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title("Correlation Heatmap - Pollutants and AQI")
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/correlation_heatmap.png", dpi=300)
    plt.close()
    print(f"Correlation heatmap saved to {RESULT_DIR}/correlation_heatmap.png")
    
    return data_model

if __name__ == "__main__":
    # For testing
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    from 3_preprocessing import preprocess_data
    from 4_aqi_calculation import calculate_aqi
    
    data = load_datasets()
    data_model, features = preprocess_data(data)
    data_model = calculate_aqi(data_model, features)
    data_model = post_processing_eda(data_model, features)

