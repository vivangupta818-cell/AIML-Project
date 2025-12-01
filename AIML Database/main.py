# -*- coding: utf-8 -*-
"""
MAIN SCRIPT
Runs all steps of the AQI Prediction ML Project in sequence
"""

import warnings
warnings.filterwarnings("ignore")

# Import all step modules
from load_data import load_datasets
from exploratory_analysis import exploratory_analysis
from preprocessing import preprocess_data
from aqi_calculation import calculate_aqi
from post_eda import post_processing_eda
from ml_modeling import train_models
from save_results import save_results

def main():
    """Main execution function"""
    print("\n" + "="*70)
    print("AQI PREDICTION ML PROJECT - EXECUTION")
    print("="*70)
    
    # Step 1: Load datasets
    data = load_datasets()
    
    # Step 2: Exploratory Data Analysis
    data = exploratory_analysis(data)
    
    # Step 3: Data Preprocessing
    data_model, features = preprocess_data(data)
    
    # Step 4: AQI Calculation
    data_model = calculate_aqi(data_model, features)
    
    # Step 5: Post-processing EDA
    data_model = post_processing_eda(data_model, features)
    
    # Step 6: Machine Learning Modeling
    model_results = train_models(data_model, features)
    
    # Step 7: Save Results
    save_results(model_results)
    
    print("\n" + "="*70)
    print("PROJECT EXECUTION COMPLETED SUCCESSFULLY!")
    print("="*70)

if __name__ == "__main__":
    main()

