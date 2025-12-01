# -*- coding: utf-8 -*-
"""
STEP 4: AQI CALCULATION USING CPCB STANDARDS
Calculates Air Quality Index based on pollutant concentrations
"""

import os
import pandas as pd

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def calculate_sub_index(C, pollutant):
    """Calculate sub-index for a pollutant based on CPCB standards"""
    breakpoints = {
        'pm25': [(0, 30, 0, 50), (31, 60, 51, 100), (61, 90, 101, 200), (91, 120, 201, 300),
                 (121, 250, 301, 400), (251, 999, 401, 500)],
        'pm10': [(0, 50, 0, 50), (51, 100, 51, 100), (101, 250, 101, 200), (251, 350, 201, 300),
                 (351, 430, 301, 400), (431, 999, 401, 500)],
        'no2':  [(0, 40, 0, 50), (41, 80, 51, 100), (81, 180, 101, 200), (181, 280, 201, 300),
                 (281, 400, 301, 400), (401, 999, 401, 500)],
        'so2':  [(0, 40, 0, 50), (41, 80, 51, 100), (81, 380, 101, 200), (381, 800, 201, 300),
                 (801, 1600, 301, 400), (1601, 9999, 401, 500)],
        'co':   [(0, 1, 0, 50), (1.1, 2, 51, 100), (2.1, 10, 101, 200), (10.1, 17, 201, 300),
                 (17.1, 34, 301, 400), (34.1, 999, 401, 500)],
        'o3':   [(0, 50, 0, 50), (51, 100, 51, 100), (101, 168, 101, 200), (169, 208, 201, 300),
                 (209, 748, 301, 400), (749, 999, 401, 500)],
    }

    for (BP_low, BP_high, I_low, I_high) in breakpoints[pollutant]:
        if BP_low <= C <= BP_high:
            return ((I_high - I_low) / (BP_high - BP_low)) * (C - BP_low) + I_low
    return None

def compute_aqi(row, features):
    """Compute AQI from pollutant sub-indices"""
    pm25 = next((f for f in features if "pm25" in f or "pm2_5" in f), None)
    pm10 = next((f for f in features if "pm10" in f), None)
    no2 = next((f for f in features if "no2" in f), None)
    so2 = next((f for f in features if "so2" in f), None)
    co = next((f for f in features if f == "co"), None)
    o3 = next((f for f in features if "o3" in f or "ozone" in f), None)
    
    subs = []
    if pm25: subs.append(calculate_sub_index(row[pm25], 'pm25'))
    if pm10: subs.append(calculate_sub_index(row[pm10], 'pm10'))
    if no2:  subs.append(calculate_sub_index(row[no2],  'no2'))
    if so2:  subs.append(calculate_sub_index(row[so2],  'so2'))
    if co:   subs.append(calculate_sub_index(row[co],   'co'))
    if o3:   subs.append(calculate_sub_index(row[o3],   'o3'))
    subs = [s for s in subs if s is not None]
    return max(subs) if subs else None

def calculate_aqi(data_model, features):
    """Calculate AQI for all records"""
    print("\n" + "="*60)
    print("STEP 4: AQI CALCULATION")
    print("="*60)
    
    print("\nCalculating AQI column...")
    data_model["computed_aqi"] = data_model.apply(
        lambda row: compute_aqi(row, features), axis=1
    )
    print(f"AQI computed for {data_model['computed_aqi'].notna().sum()} records")
    
    # Remove rows where AQI could not be computed
    rows_before = len(data_model)
    data_model.dropna(subset=["computed_aqi"], inplace=True)
    rows_after = len(data_model)
    print(f"Removed {rows_before - rows_after} rows with invalid AQI")
    print("AQI successfully computed!")
    
    # Save computed AQI for documentation
    data_model.to_csv(f"{RESULT_DIR}/computed_aqi_values.csv", index=False)
    print(f"Saved computed AQI values to {RESULT_DIR}/computed_aqi_values.csv")
    
    return data_model

if __name__ == "__main__":
    # For testing
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    from 3_preprocessing import preprocess_data
    
    data = load_datasets()
    data_model, features = preprocess_data(data)
    data_model = calculate_aqi(data_model, features)
    print(f"\nFinal data shape: {data_model.shape}")

