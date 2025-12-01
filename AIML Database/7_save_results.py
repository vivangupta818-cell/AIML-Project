# -*- coding: utf-8 -*-
"""
STEP 7: SAVE RESULTS
Saves all model results, plots, and performance metrics
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns

# Create results directory
RESULT_DIR = "results"
os.makedirs(RESULT_DIR, exist_ok=True)

def save_results(model_results):
    """Save all model results and visualizations"""
    print("\n" + "="*60)
    print("STEP 7: SAVING RESULTS")
    print("="*60)
    
    lr = model_results['lr']
    rf = model_results['rf']
    y_test = model_results['y_test']
    features = model_results['features']
    
    # Save model performance
    with open(f"{RESULT_DIR}/model_performance.txt", "w") as f:
        f.write("===== MODEL PERFORMANCE =====\n\n")
        f.write(f"Linear Regression:\n")
        f.write(f"  RMSE: {lr['rmse']:.3f}\n")
        f.write(f"  R² Score: {lr['r2']:.3f}\n\n")
        f.write(f"Random Forest:\n")
        f.write(f"  RMSE: {rf['rmse']:.3f}\n")
        f.write(f"  R² Score: {rf['r2']:.3f}\n")
    print(f"Model performance saved to {RESULT_DIR}/model_performance.txt")
    
    # Save prediction graphs
    print("\n--- Generating prediction plots ---")
    for name, pred in [("LinearRegression", lr['pred']), ("RandomForest", rf['pred'])]:
        plt.figure(figsize=(8, 6))
        plt.scatter(y_test, pred, alpha=0.5, s=20)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Perfect Prediction')
        plt.xlabel("Actual AQI", fontsize=12)
        plt.ylabel("Predicted AQI", fontsize=12)
        plt.title(f"{name} - Actual vs Predicted AQI", fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"{RESULT_DIR}/{name}_actual_vs_pred.png", dpi=300)
        plt.close()
        print(f"  [OK] {name} plot saved")
    
    # Feature importance for Random Forest
    print("\n--- Generating feature importance plot ---")
    importances = rf['model'].feature_importances_
    feature_names = [f.upper() for f in features]
    plt.figure(figsize=(8, 6))
    sns.barplot(x=feature_names, y=importances, palette='viridis')
    plt.title("Random Forest Feature Importance", fontsize=14)
    plt.xlabel("Features", fontsize=12)
    plt.ylabel("Importance", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/feature_importance.png", dpi=300)
    plt.close()
    print(f"Feature importance plot saved to {RESULT_DIR}/feature_importance.png")
    
    print("\n" + "="*60)
    print("=== ALL RESULTS SAVED SUCCESSFULLY IN THE /results FOLDER ===")
    print("="*60)

if __name__ == "__main__":
    # For testing
    import sys
    sys.path.append('.')
    from 1_load_data import load_datasets
    from 3_preprocessing import preprocess_data
    from 4_aqi_calculation import calculate_aqi
    from 5_post_eda import post_processing_eda
    from 6_ml_modeling import train_models
    
    data = load_datasets()
    data_model, features = preprocess_data(data)
    data_model = calculate_aqi(data_model, features)
    data_model = post_processing_eda(data_model, features)
    results = train_models(data_model, features)
    save_results(results)

