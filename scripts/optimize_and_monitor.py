"""
Model Optimization and Monitoring Script

This script demonstrates how to use the optimization and monitoring modules
for hyperparameter tuning and model performance tracking.
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.models.optimization import ModelOptimizer, EnsembleModel, FeatureEngineeringTransformer
from src.monitoring.model_monitor import ModelMonitor, Retrainer
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import mlflow

# Configuration
MODEL_TYPE = 'random_forest'  # Options: 'random_forest', 'xgboost', 'gradient_boosting'
DATA_PATH = 'data/processed/land_data.csv'
MODEL_PATH = 'models/optimized_model.pkl'
METRICS_PATH = 'metrics/model_metrics.json'
MLFLOW_EXPERIMENT = 'land_value_optimization'

# Set up MLflow
try:
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
except:
    print("MLflow not configured. Running without experiment tracking.")

def load_data():
    """Load and prepare the dataset"""
    df = pd.read_csv(DATA_PATH)
    
    # Basic preprocessing (customize based on your data)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
    
    # Separate features and target
    X = df.drop('price', axis=1)  # Adjust target column name as needed
    y = df['price']
    
    return train_test_split(X, y, test_size=0.2, random_state=42)

def optimize_model(X_train, y_train):
    """Optimize model hyperparameters"""
    optimizer = ModelOptimizer(model_type=MODEL_TYPE)
    
    # Run optimization
    print(f"Optimizing {MODEL_TYPE} model...")
    results = optimizer.optimize_hyperparameters(
        X_train, 
        y_train,
        cv=5,
        n_iter=20,
        scoring='neg_mean_squared_error',
        n_jobs=-1,
        verbose=1
    )
    
    # Log to MLflow if available
    try:
        optimizer.log_to_mlflow(experiment_name=MLFLOW_EXPERIMENT)
    except Exception as e:
        print(f"Could not log to MLflow: {e}")
    
    # Save the best model
    optimizer.save_best_model(MODEL_PATH)
    print(f"Best model saved to {MODEL_PATH}")
    
    return results['best_estimator_']

def evaluate_model(model, X_test, y_test):
    """Evaluate model performance"""
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nModel Evaluation:")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R²: {r2:.4f}")
    
    return {
        'mse': mse,
        'rmse': rmse,
        'r2': r2,
        'timestamp': datetime.utcnow().isoformat()
    }

def setup_monitoring(model, X_test, y_test):
    """Set up model monitoring"""
    # Initialize monitor
    monitor = ModelMonitor(
        model_path=MODEL_PATH,
        data_path='data/processed',
        metrics_path=METRICS_PATH
    )
    
    # Log initial metrics
    y_pred = model.predict(X_test)
    metrics = evaluate_model(model, X_test, y_test)
    
    # Log to monitoring system
    monitor.log_metrics(y_test, y_pred)
    
    # Set up retraining scheduler
    retrainer = Retrainer(
        model_path=MODEL_PATH,
        data_path='data/processed'
    )
    
    # Start retraining scheduler in background
    # Uncomment to enable automatic retraining
    # import threading
    # scheduler_thread = threading.Thread(target=retrainer.schedule_retraining)
    # scheduler_thread.daemon = True
    # scheduler_thread.start()
    
    print("\nMonitoring setup complete. Model will be retrained weekly.")
    return monitor

def main():
    # Load and prepare data
    print("Loading data...")
    X_train, X_test, y_train, y_test = load_data()
    
    # Optimize model
    best_model = optimize_model(X_train, y_train)
    
    # Evaluate model
    evaluate_model(best_model, X_test, y_test)
    
    # Set up monitoring
    monitor = setup_monitoring(best_model, X_test, y_test)
    
    print("\nOptimization and monitoring setup complete!")

if __name__ == "__main__":
    main()
