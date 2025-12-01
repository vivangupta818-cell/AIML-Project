# -*- coding: utf-8 -*-
"""
STEP 3: DATA PREPROCESSING
Cleans data, handles missing values, and prepares features
"""

import os
import pandas as pd
from io import StringIO

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def save_dataframe_info(df, filename):
    """Save df.info() output to a file"""
    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    
    filepath = os.path.join(RESULT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("PREPROCESSED DATA INFO\n")
        f.write("="*60 + "\n\n")
        f.write(info_str)
        f.write("\n" + "="*60 + "\n")
    
    print(f"Preprocessed data info saved to {filepath}")

def save_dataframe_head(df, filename, n=5):
    """Save df.head() output to a file"""
    filepath = os.path.join(RESULT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write(f"PREPROCESSED DATA HEAD (First {n} rows)\n")
        f.write("="*60 + "\n\n")
        f.write(df.head(n).to_string())
        f.write("\n\n" + "="*60 + "\n")
    
    print(f"Preprocessed data head saved to {filepath}")

def preprocess_data(data):
    """Preprocess the dataset"""
    print("\n" + "="*60)
    print("STEP 3: DATA PREPROCESSING")
    print("="*60)
    
    # 3.1 Clean column names
    print("\n--- Cleaning column names ---")
    data.columns = [
        col.lower().strip().replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")
        for col in data.columns
    ]
    print("Column names cleaned!")
    
    # 3.2 Handle date columns
    print("\n--- Processing date columns ---")
    date_columns = [c for c in data.columns if 'date' in c]
    if date_columns:
        data['date'] = pd.to_datetime(data[date_columns[0]], errors='coerce')
        print(f"Date column processed: {date_columns[0]}")
    else:
        print("No date columns found")
    
    # 3.3 Detect pollutant columns
    print("\n--- Detecting pollutant columns ---")
    pm25 = next((c for c in data.columns if "pm25" in c or "pm2_5" in c), None)
    pm10 = next((c for c in data.columns if "pm10" in c), None)
    no2 = next((c for c in data.columns if "no2" in c), None)
    so2 = next((c for c in data.columns if "so2" in c), None)
    co = next((c for c in data.columns if c == "co"), None)
    o3 = next((c for c in data.columns if "o3" in c or "ozone" in c), None)
    
    features = [c for c in [pm25, pm10, no2, so2, co, o3] if c]
    print(f"Detected pollutant features: {features}")
    
    # 3.4 Extract features for modeling
    print("\n--- Extracting features for modeling ---")
    data_model = data[features].copy()
    print(f"Features extracted: {data_model.shape}")
    
    # 3.5 Convert to numeric and handle non-numeric values
    print("\n--- Converting to numeric types ---")
    data_model = data_model.apply(pd.to_numeric, errors='coerce')
    print("Conversion complete!")
    
    # 3.6 Check missing values before filling
    print("\n--- Missing values in features (before filling) ---")
    missing_before = data_model.isnull().sum()
    print(missing_before[missing_before > 0])
    
    # Save missing values before filling
    if len(missing_before[missing_before > 0]) > 0:
        filepath = os.path.join(RESULT_DIR, "missing_values_before_filling.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("="*60 + "\n")
            f.write("MISSING VALUES BEFORE FILLING\n")
            f.write("="*60 + "\n\n")
            f.write(missing_before[missing_before > 0].to_string())
            f.write("\n\n" + "="*60 + "\n")
        print(f"Missing values (before) saved to {filepath}")
    
    # 3.7 Fill missing values
    print("\n--- Filling missing values with median ---")
    data_model.fillna(data_model.median(), inplace=True)
    print("Missing values filled!")
    
    # 3.8 Check missing values after filling
    print("\n--- Missing values in features (after filling) ---")
    missing_after = data_model.isnull().sum()
    print(missing_after[missing_after > 0])
    
    # Save preprocessed data info and head
    print("\n--- Saving preprocessed data info ---")
    save_dataframe_info(data_model, "preprocessed_data_info.txt")
    
    print("\n--- Saving preprocessed data head ---")
    save_dataframe_head(data_model, "preprocessed_data_head.txt", n=5)
    
    # Display info
    print("\n--- Preprocessed data info ---")
    data_model.info()
    
    # Display head
    print("\n--- Preprocessed data head ---")
    print(data_model.head())
    
    return data_model, features

if __name__ == "__main__":
    # For testing
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    
    data = load_datasets()
    data_model, features = preprocess_data(data)
    print(f"\nPreprocessed data shape: {data_model.shape}")
    print(f"Features: {features}")

