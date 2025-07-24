"""
Train Crop Yield Prediction Model

This script trains machine learning models for predicting crop yields in Kenya.
"""

import os
import sys
import json
import joblib
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class YieldModelTrainer:
    """Class for training crop yield prediction models."""
    
    def __init__(self, data_dir='data', model_dir='models'):
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'xgboost': XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        self.results = {}
        self.best_model = None
        self.best_score = -np.inf
    
    def load_data(self):
        """Load or generate sample yield data."""
        data_files = list(self.data_dir.glob('**/*yield*.csv'))
        if not data_files:
            logger.warning("No yield data found. Generating sample data...")
            return self._create_sample_data()
        
        data_file = data_files[0]
        logger.info(f"Loading data from: {data_file}")
        return pd.read_csv(data_file)
    
    def _create_sample_data(self):
        """Generate sample crop yield data."""
        np.random.seed(42)
        n_samples = 1000
        
        data = {
            'county': np.random.choice(['Nairobi', 'Nakuru', 'Mombasa', 'Kisumu'], n_samples),
            'crop': np.random.choice(['Maize', 'Wheat', 'Beans', 'Potatoes'], n_samples),
            'soil_type': np.random.choice(['clay_loam', 'volcanic', 'sandy', 'loam'], n_samples),
            'elevation': np.random.normal(1500, 500, n_samples).astype(int),
            'rainfall': np.random.normal(1000, 300, n_samples).astype(int),
            'temperature': np.random.normal(25, 3, n_samples).round(1),
            'yield_kg_per_ha': np.random.normal(2000, 1000, n_samples).astype(int)
        }
        
        # Save sample data
        sample_path = self.data_dir / 'sample_yield_data.csv'
        df = pd.DataFrame(data)
        df.to_csv(sample_path, index=False)
        logger.info(f"Saved sample data to: {sample_path}")
        return df
    
    def preprocess_data(self, df):
        """Prepare data for modeling."""
        X = df.drop(columns=['yield_kg_per_ha'], errors='ignore')
        y = df['yield_kg_per_ha']
        
        numeric_features = X.select_dtypes(include='number').columns.tolist()
        categorical_features = X.select_dtypes(include='object').columns.tolist()
        
        preprocessor = ColumnTransformer([
            ('num', Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ]), numeric_features),
            ('cat', Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ]), categorical_features)
        ])
        
        return X, y, preprocessor
    
    def train_models(self, X, y, preprocessor):
        """Train and evaluate models."""
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('model', model)
            ])
            
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            
            score = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            self.results[name] = {
                'model': pipeline,
                'r2': score,
                'rmse': rmse
            }
            
            if score > self.best_score:
                self.best_score = score
                self.best_model = name
            
            logger.info(f"{name} - R²: {score:.4f}, RMSE: {rmse:.2f}")
    
    def save_models(self):
        """Save trained models and results."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = self.model_dir / f'yield_model_{timestamp}'
        output_dir.mkdir(exist_ok=True)
        
        # Save each model
        for name, result in self.results.items():
            model_path = output_dir / f"{name}.joblib"
            joblib.dump(result['model'], model_path)
        
        # Save results summary
        summary = {
            'best_model': self.best_model,
            'best_score': self.best_score,
            'models': {name: {'r2': res['r2'], 'rmse': res['rmse']} 
                      for name, res in self.results.items()}
        }
        
        with open(output_dir / 'results.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        logger.info(f"Models and results saved to: {output_dir}")
        return output_dir

def main():
    """Run the model training pipeline."""
    try:
        logger.info("Starting crop yield model training...")
        trainer = YieldModelTrainer()
        
        # Load and preprocess data
        df = trainer.load_data()
        logger.info(f"Data shape: {df.shape}"}
        
        X, y, preprocessor = trainer.preprocess_data(df)
        
        # Train models
        trainer.train_models(X, y, preprocessor)
        
        # Save results
        output_dir = trainer.save_models()
        logger.info(f"\nBest model: {trainer.best_model} (R²: {trainer.best_score:.4f})")
        logger.info(f"Results saved to: {output_dir}")
        
        return 0
    except Exception as e:
        logger.error(f"Error in model training: {e}", exc_info=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())
