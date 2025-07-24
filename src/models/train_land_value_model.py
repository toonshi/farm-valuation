"""
Train Land Value Prediction Model

This script trains machine learning models for predicting land values in Kenya
using the engineered features from the feature engineering pipeline.
"""

import os
import sys
import json
import logging
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('model_training.log')
    ]
)
logger = logging.getLogger(__name__)

class ModelTrainer:
    """Class for training and evaluating land value prediction models."""
    
    def __init__(self, data_dir='data', model_dir='models'):
        """Initialize the model trainer with directories for data and models."""
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize models to train
        self.models = {
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=0.1),
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'xgboost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        }
        
        # Store model results
        self.results = {}
        self.best_model = None
        self.best_score = -np.inf
    
    def load_data(self):
        """Load and prepare the data for modeling."""
        logger.info("Loading data...")
        
        # Look for processed data files
        processed_files = list(self.data_dir.glob('**/*.csv'))
        if not processed_files:
            raise FileNotFoundError("No processed data files found. Please run the data processing pipeline first.")
        
        # Use the first available CSV file
        data_file = processed_files[0]
        logger.info(f"Loading data from: {data_file}")
        
        try:
            df = pd.read_csv(data_file)
            logger.info(f"Loaded data with shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def preprocess_data(self, df):
        """Preprocess the data for modeling."""
        logger.info("Preprocessing data...")
        
        # Make a copy of the dataframe
        df = df.copy()
        
        # Ensure we have the target variable
        if 'price_per_acre' not in df.columns and 'price_per_acre_millions' in df.columns:
            df['price_per_acre'] = df['price_per_acre_millions'] * 1_000_000
        
        if 'price_per_acre' not in df.columns:
            raise ValueError("Target variable 'price_per_acre' not found in the data")
        
        # Separate features and target
        X = df.drop(columns=['price_per_acre'], errors='ignore')
        y = df['price_per_acre']
        
        # Identify numeric and categorical features
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        
        logger.info(f"Numeric features: {numeric_features}")
        logger.info(f"Categorical features: {categorical_features}")
        
        # Create preprocessing pipelines
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine preprocessing steps
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, numeric_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return X, y, preprocessor
    
    def train_models(self, X, y, preprocessor, test_size=0.2, random_state=42):
        """Train multiple models and evaluate their performance."""
        logger.info("Training models...")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Train and evaluate each model
        for name, model in self.models.items():
            logger.info(f"\nTraining {name}...")
            
            try:
                # Create pipeline with preprocessing and model
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('model', model)
                ])
                
                # Train the model
                pipeline.fit(X_train, y_train)
                
                # Make predictions
                y_pred_train = pipeline.predict(X_train)
                y_pred_test = pipeline.predict(X_test)
                
                # Calculate metrics
                train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
                train_mae = mean_absolute_error(y_train, y_pred_train)
                test_mae = mean_absolute_error(y_test, y_pred_test)
                train_r2 = r2_score(y_train, y_pred_train)
                test_r2 = r2_score(y_test, y_pred_test)
                
                # Store results
                self.results[name] = {
                    'model': pipeline,
                    'train_rmse': train_rmse,
                    'test_rmse': test_rmse,
                    'train_mae': train_mae,
                    'test_mae': test_mae,
                    'train_r2': train_r2,
                    'test_r2': test_r2,
                    'feature_importances': self._get_feature_importances(pipeline, X) 
                    if hasattr(model, 'feature_importances_') or hasattr(model, 'coef_') else None
                }
                
                # Update best model
                if test_r2 > self.best_score:
                    self.best_score = test_r2
                    self.best_model = name
                
                logger.info(f"{name} - Test R²: {test_r2:.4f}, Test RMSE: {test_rmse:,.2f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
    
    def _get_feature_importances(self, pipeline, X):
        """Extract feature importances from the model."""
        try:
            # Get the model from the pipeline
            model = pipeline.named_steps['model']
            
            # Get feature names after one-hot encoding
            preprocessor = pipeline.named_steps['preprocessor']
            
            # Get feature names for numeric features
            numeric_features = preprocessor.named_transformers_['num'].get_feature_names_out(
                input_features=X.select_dtypes(include=['int64', 'float64']).columns
            )
            
            # Get feature names for categorical features
            categorical_features = preprocessor.named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(
                input_features=X.select_dtypes(include=['object']).columns
            )
            
            # Combine all feature names
            feature_names = list(numeric_features) + list(categorical_features)
            
            # Get feature importances or coefficients
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                importances = np.abs(model.coef_)
            else:
                return None
            
            # Create a DataFrame with feature importances
            feature_importances = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            return feature_importances.to_dict('records')
            
        except Exception as e:
            logger.warning(f"Could not extract feature importances: {e}")
            return None
    
    def save_models(self):
        """Save trained models and results."""
        logger.info("\nSaving models and results...")
        
        # Create a timestamp for the model version
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_version = f"land_value_model_{timestamp}"
        version_dir = self.model_dir / model_version
        version_dir.mkdir(parents=True, exist_ok=True)
        
        # Save each model
        for name, result in self.results.items():
            model_path = version_dir / f"{name}.joblib"
            joblib.dump(result['model'], model_path)
            logger.info(f"Saved {name} model to {model_path}")
        
        # Save results summary
        results_summary = {
            'best_model': self.best_model,
            'best_score': self.best_score,
            'models': {}
        }
        
        for name, result in self.results.items():
            results_summary['models'][name] = {
                'test_rmse': result['test_rmse'],
                'test_mae': result['test_mae'],
                'test_r2': result['test_r2']
            }
        
        # Save results to JSON
        results_path = version_dir / 'results.json'
        with open(results_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        logger.info(f"Saved results summary to {results_path}")
        
        # Save feature importances for the best model
        if self.best_model and self.results[self.best_model]['feature_importances']:
            feature_importances = pd.DataFrame(
                self.results[self.best_model]['feature_importances']
            )
            feature_importances.to_csv(
                version_dir / 'feature_importances.csv', 
                index=False
            )
            logger.info(f"Saved feature importances for {self.best_model}")
        
        return version_dir

def main():
    """Main function to run the model training pipeline."""
    try:
        logger.info("=== Starting Land Value Model Training ===")
        
        # Initialize the model trainer
        trainer = ModelTrainer()
        
        # Load and preprocess data
        df = trainer.load_data()
        X, y, preprocessor = trainer.preprocess_data(df)
        
        # Train models
        trainer.train_models(X, y, preprocessor)
        
        # Save models and results
        output_dir = trainer.save_models()
        
        logger.info(f"\n=== Model Training Complete ===")
        logger.info(f"Best model: {trainer.best_model} (R²: {trainer.best_score:.4f})")
        logger.info(f"Results and models saved to: {output_dir}")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error in model training: {e}", exc_info=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())
