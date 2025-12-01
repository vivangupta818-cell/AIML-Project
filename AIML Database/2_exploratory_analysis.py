# -*- coding: utf-8 -*-
"""
STEP 2: EXPLORATORY DATA ANALYSIS
Performs initial data exploration and saves results
"""

import os
import pandas as pd
import sys
from io import StringIO

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def save_dataframe_info(df, filename="dataset_info.txt"):
    """Save df.info() output to a file"""
    # Capture the info() output
    buffer = StringIO()
    df.info(buf=buffer)
    info_str = buffer.getvalue()
    
    # Save to file
    filepath = os.path.join(RESULT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("DATASET INFO\n")
        f.write("="*60 + "\n\n")
        f.write(info_str)
        f.write("\n" + "="*60 + "\n")
    
    print(f"Dataset info saved to {filepath}")
    return filepath

def save_dataframe_head(df, filename="dataset_head.txt", n=5):
    """Save df.head() output to a file"""
    filepath = os.path.join(RESULT_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write(f"DATASET HEAD (First {n} rows)\n")
        f.write("="*60 + "\n\n")
        f.write(df.head(n).to_string())
        f.write("\n\n" + "="*60 + "\n")
    
    print(f"Dataset head saved to {filepath}")
    return filepath

def exploratory_analysis(data):
    """Perform exploratory data analysis"""
    print("\n" + "="*60)
    print("STEP 2: EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Save df.head() to file
    print("\n--- Saving Dataset Head (First 5 rows) ---")
    save_dataframe_head(data, "dataset_head.txt", n=5)
    
    # Display head
    print("\n--- Dataset Head (First 5 rows) ---")
    print(data.head())
    
    # Save df.info() to file
    print("\n--- Saving Dataset Info ---")
    save_dataframe_info(data, "dataset_info.txt")
    
    # Display info
    print("\n--- Dataset Info ---")
    data.info()
    
    # Dataset shape
    print("\n--- Dataset Shape ---")
    print(f"Shape: {data.shape}")
    
    # Missing values
    print("\n--- Missing Values ---")
    missing_values = data.isnull().sum()
    missing_count = missing_values[missing_values > 0]
    print(missing_count)
    
    # Save missing values to file
    if len(missing_count) > 0:
        filepath = os.path.join(RESULT_DIR, "missing_values.txt")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("="*60 + "\n")
            f.write("MISSING VALUES SUMMARY\n")
            f.write("="*60 + "\n\n")
            f.write(missing_count.to_string())
            f.write("\n\n" + "="*60 + "\n")
        print(f"Missing values summary saved to {filepath}")
    
    # Dataset statistics
    print("\n--- Dataset Statistics ---")
    stats = data.describe()
    print(stats)
    
    # Save statistics to file
    filepath = os.path.join(RESULT_DIR, "dataset_statistics.txt")
    with open(filepath, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("DATASET STATISTICS\n")
        f.write("="*60 + "\n\n")
        f.write(stats.to_string())
        f.write("\n\n" + "="*60 + "\n")
    print(f"Dataset statistics saved to {filepath}")
    
    return data

if __name__ == "__main__":
    # For testing - load data first
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    
    data = load_datasets()
    data = exploratory_analysis(data)

