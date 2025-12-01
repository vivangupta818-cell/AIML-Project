# -*- coding: utf-8 -*-
"""
STEP 1: LOAD DATASETS
Loads all CSV files and combines them into a single dataframe
"""

import os
import pandas as pd

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def load_datasets():
    """Load all CSV files and combine them"""
    print("\n" + "="*60)
    print("STEP 1: LOADING DATASETS")
    print("="*60)
    
    file_paths = [
        "Ashok Vihar, Delhi - DPCC.csv",
        "Ballygunge, Kolkata - WBPCB.csv",
        "Bandra, Mumbai - MPCB.csv",
        "BTM Layout, Bengaluru - CPCB.csv",
        "Central University, Hyderabad - TSPCB.csv",
        "Manali, Chennai - CPCB.csv",
    ]
    
    dfs = []
    for path in file_paths:
        if os.path.exists(path):
            city = os.path.basename(path).split("-")[0].strip()
            df = pd.read_csv(path)
            df["City"] = city
            dfs.append(df)
            print(f"[OK] Loaded: {path}")
        else:
            print(f"[WARNING] File not found -> {path}")
    
    if not dfs:
        raise RuntimeError("No CSV files loaded. Check file names.")
    
    # Combine all datasets
    data = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal records after combining: {len(data)}")
    print(f"Total columns: {len(data.columns)}")
    
    return data

if __name__ == "__main__":
    data = load_datasets()
    print(f"\nData shape: {data.shape}")

