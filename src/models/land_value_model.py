"""Kenya-specific land value prediction model."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from geopy.distance import geodesic
from typing import Dict, List, Optional, Tuple, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KenyaLandValueModel:
    """A machine learning model for predicting land values in Kenya.
    
    Features:
    - Location (county, latitude, longitude)
    - Land characteristics (size, soil type, elevation)
    - Infrastructure (distance to roads, water, electricity)
    - Climate (rainfall, temperature)
    - Land use type (agricultural, residential, commercial)
    """
    
    def __init__(self, model_path: Optional[str] = None):
        """Initialize the Kenya land value prediction model."""
        self.model = None
        self.preprocessor = None
        
        # Define feature columns
        self.numerical_features = [
            'latitude', 'longitude', 'land_size', 'elevation',
            'distance_to_road', 'distance_to_water', 'distance_to_city',
            'soil_ph', 'rainfall', 'temperature'
        ]
        
        self.categorical_features = [
            'county', 'land_use_type', 'soil_type', 'infrastructure_quality'
        ]
        
        self.target_column = 'price_per_acre'
        
        # Load model if path is provided
        if model_path and os.path.exists(model_path):
            self.load(model_path)
    
    def _create_preprocessor(self):
        """Create the preprocessing pipeline for Kenya land data."""
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, make_column_selector(dtype_include=np.number)),
                ('cat', categorical_transformer, make_column_selector(dtype_include=object))
            ]
        )
        
        return preprocessor
    
    def preprocess_data(self, X: pd.DataFrame, y: Optional[pd.Series] = None, 
                       fit: bool = False) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
        """Preprocess the input data."""
        X_processed = X.copy()
        X_processed = self._add_derived_features(X_processed)
        
        if fit or self.preprocessor is None:
            self.preprocessor = self._create_preprocessor()
        
        if fit:
            if y is not None:
                X_transformed = self.preprocessor.fit_transform(X_processed)
                return X_transformed, y.values
            return self.preprocessor.fit_transform(X_processed)
        else:
            if y is not None:
                return self.preprocessor.transform(X_processed), y.values
            return self.preprocessor.transform(X_processed)
    
    def create_model(self):
        """Create and return a new model instance with optimized parameters."""
        return RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
    
    def fit(self, X, y):
        """Train the model on the given data.
        
        Args:
            X (pd.DataFrame): Training features
            y (pd.Series): Target values
            
        Returns:
            self: Returns self for method chaining
        """
        # Add derived features
        X_processed = self._add_derived_features(X)
        
        # Preprocess the data
        X_processed, y_processed = self.preprocess_data(X_processed, y, fit=True)
        
        # Create and train the model
        self.model = self.create_model()
        self.model.fit(X_processed, y_processed)
        
        return self
    
    def predict(self, X):
        """Make predictions on new data.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            np.ndarray: Predicted land values
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first or load a pre-trained model.")
        
        # Add derived features
        X_processed = self._add_derived_features(X)
        
        # Preprocess the data
        X_processed = self.preprocess_data(X_processed)
        
        # Make predictions
        return self.model.predict(X_processed)
    
    def evaluate(self, X, y):
        """Evaluate the model on test data.
        
        Args:
            X (pd.DataFrame): Test features
            y (pd.Series): True target values
            
        Returns:
            dict: Dictionary of evaluation metrics
        """
        y_pred = self.predict(X)
        
        return {
            'rmse': np.sqrt(mean_squared_error(y, y_pred)),
            'mae': mean_absolute_error(y, y_pred),
            'r2': r2_score(y, y_pred)
        }
    
    def save(self, path):
        """Save the model to disk.
        
        Args:
            path (str): Path to save the model
        """
        model_data = {
            'model': self.model,
            'preprocessor': self.preprocessor,
            'feature_columns': self.feature_columns,
            'categorical_features': self.categorical_features,
            'numerical_features': self.numerical_features,
            'target_column': self.target_column
        }
        joblib.dump(model_data, path)
    
    def load(self, path):
        """Load a pre-trained model from disk.
        
        Args:
            path (str): Path to the saved model
        """
        model_data = joblib.load(path)
        self.model = model_data['model']
        self.preprocessor = model_data['preprocessor']
        self.feature_columns = model_data['feature_columns']
        self.categorical_features = model_data['categorical_features']
        self.numerical_features = model_data['numerical_features']
        self.target_column = model_data['target_column']
    
    def _add_derived_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Add Kenya-specific derived features."""
        X = X.copy()
        
        # Add distance to major cities (Nairobi, Mombasa, Kisumu)
        major_cities = {
            'nairobi': (-1.2921, 36.8219),
            'mombasa': (-4.0435, 39.6682),
            'kisumu': (-0.1022, 34.7617)
        }
        
        for city, (lat, lon) in major_cities.items():
            X[f'distance_to_{city}_km'] = X.apply(
                lambda row: geodesic(
                    (row['latitude'], row['longitude']),
                    (lat, lon)
                ).km,
                axis=1
            )
        
        # Add agro-ecological zone based on location
        def get_agro_zone(row):
            altitude = row.get('elevation', 0)
            rainfall = row.get('rainfall', 800)  # mm/year
            
            if altitude > 1800:
                return 'Highland' if rainfall > 1000 else 'Semi-Arid Highland'
            elif altitude > 1200:
                return 'Midland' if rainfall > 800 else 'Semi-Arid Lowland'
            else:
                return 'Lowland' if rainfall > 600 else 'Arid'
        
        X['agro_ecological_zone'] = X.apply(get_agro_zone, axis=1)
        
        # Add soil productivity index
        soil_productivity = {
            'volcanic': 0.9, 'clay_loam': 0.8, 'silty_loam': 0.75,
            'loam': 0.7, 'sandy_loam': 0.6, 'clay': 0.5,
            'sandy': 0.4, 'black_cotton': 0.65, 'red_soil': 0.7
        }
        
        X['soil_productivity'] = X['soil_type'].map(
            lambda x: soil_productivity.get(x, 0.5)
        )
        
        return X


def train_land_value_model(data_path, model_save_path):
    """Train and save a land value prediction model.
    
    Args:
        data_path (str): Path to the training data CSV file
        model_save_path (str): Path to save the trained model
    """
    # Load data
    data = pd.read_csv(data_path)
    
    # Split into features and target
    X = data.drop('land_value', axis=1)
    y = data['land_value']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train the model
    model = LandValueModel()
    model.fit(X_train, y_train)
    
    # Evaluate the model
    metrics = model.evaluate(X_test, y_test)
    print("Model evaluation metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save the model
    model.save(model_save_path)
    print(f"Model saved to {model_save_path}")
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train a land value prediction model')
    parser.add_argument('--data', type=str, required=True, help='Path to training data CSV')
    parser.add_argument('--output', type=str, default='models/land_value_model.pkl',
                      help='Path to save the trained model')
    
    args = parser.parse_args()
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Train and save the model
    train_land_value_model(args.data, args.output)
