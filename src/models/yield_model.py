"""Crop yield prediction model for new farmers."""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from geopy.distance import geodesic

class YieldModel:
    """A machine learning model for predicting crop yields for new farmers.
    
    Features:
    - Location (latitude, longitude)
    - Land size (acres)
    - Crop type (categorical)
    - Soil type (categorical)
    - Irrigation (boolean)
    - Fertilizer usage (categorical: low, medium, high)
    - Precipitation (mm/year)
    - Temperature (average annual °C)
    """
    
    def __init__(self, model_path=None):
        """Initialize the yield prediction model.
        
        Args:
            model_path (str, optional): Path to a pre-trained model. Defaults to None.
        """
        self.model = None
        self.preprocessor = None
        self.feature_columns = [
            'latitude', 'longitude', 'land_size', 'crop_type',
            'soil_type', 'irrigation', 'fertilizer_usage',
            'precipitation', 'temperature'
        ]
        self.categorical_features = ['crop_type', 'soil_type', 'fertilizer_usage']
        self.numerical_features = [
            'latitude', 'longitude', 'land_size', 'precipitation', 'temperature'
        ]
        self.binary_features = ['irrigation']
        self.target_column = 'yield'
        
        if model_path and os.path.exists(model_path):
            self.load(model_path)
    
    def preprocess_data(self, X, y=None, fit=False):
        """Preprocess the input data.
        
        Args:
            X (pd.DataFrame): Input features
            y (pd.Series, optional): Target values. Defaults to None.
            fit (bool, optional): Whether to fit the preprocessor. Defaults to False.
            
        Returns:
            tuple: (X_processed, y) if y is not None, else X_processed
        """
        # Create preprocessing pipeline
        numeric_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])
        
        binary_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(drop='if_binary', handle_unknown='ignore'))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features),
                ('binary', binary_transformer, self.binary_features)
            ])
        
        if fit:
            self.preprocessor = preprocessor
            if y is not None:
                X_processed = preprocessor.fit_transform(X)
                return X_processed, y.values
            return preprocessor.fit_transform(X)
        else:
            if self.preprocessor is None:
                raise ValueError("Preprocessor not fitted. Call fit() first or provide a pre-trained model.")
            if y is not None:
                return self.preprocessor.transform(X), y.values
            return self.preprocessor.transform(X)
    
    def create_model(self):
        """Create and return a new model instance."""
        return GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=5,
            random_state=42,
            loss='huber'  # More robust to outliers
        )
    
    def fit(self, X, y):
        """Train the model on the given data.
        
        Args:
            X (pd.DataFrame): Training features
            y (pd.Series): Target values (yield per acre)
            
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
            np.ndarray: Predicted crop yields (per acre)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first or load a pre-trained model.")
        
        # Add derived features
        X_processed = self._add_derived_features(X)
        
        # Preprocess the data
        X_processed = self.preprocess_data(X_processed)
        
        # Make predictions (ensure non-negative yields)
        return np.maximum(0, self.model.predict(X_processed))
    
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
            'r2': r2_score(y, y_pred),
            'mape': self._mean_absolute_percentage_error(y, y_pred)
        }
    
    def _mean_absolute_percentage_error(self, y_true, y_pred):
        """Calculate MAPE (Mean Absolute Percentage Error)."""
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        # Avoid division by zero
        mask = y_true != 0
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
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
            'binary_features': self.binary_features,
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
        self.binary_features = model_data.get('binary_features', [])
        self.target_column = model_data['target_column']
    
    def _add_derived_features(self, X):
        """Add derived features to the input data.
        
        Args:
            X (pd.DataFrame): Input features
            
        Returns:
            pd.DataFrame: DataFrame with additional derived features
        """
        X = X.copy()
        
        # Add growing degree days (GDD) if not present
        if 'growing_degree_days' not in X.columns and 'temperature' in X.columns:
            # Base temperature for common crops (can be crop-specific)
            base_temp = 10  # °C, typical base temperature for many crops
            X['growing_degree_days'] = X['temperature'].apply(
                lambda t: max(0, t - base_temp) * 365  # Simple approximation
            )
        
        # Add climate zone based on temperature and precipitation
        if 'climate_zone' not in X.columns and 'temperature' in X.columns and 'precipitation' in X.columns:
            def get_climate_zone(row):
                if row['precipitation'] < 250:
                    return 'arid'
                elif 250 <= row['precipitation'] < 500:
                    return 'semi_arid'
                elif 500 <= row['precipitation'] < 1000:
                    return 'temperate'
                else:
                    return 'tropical'
            
            X['climate_zone'] = X.apply(get_climate_zone, axis=1)
            self.categorical_features.append('climate_zone')
        
        return X


def train_yield_model(data_path, model_save_path):
    """Train and save a yield prediction model.
    
    Args:
        data_path (str): Path to the training data CSV file
        model_save_path (str): Path to save the trained model
    """
    # Load data
    data = pd.read_csv(data_path)
    
    # Ensure required columns are present
    required_columns = ['yield', 'crop_type', 'soil_type', 'irrigation', 'fertilizer_usage',
                       'latitude', 'longitude', 'land_size', 'precipitation', 'temperature']
    
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns in data: {', '.join(missing_columns)}")
    
    # Split into features and target
    X = data.drop('yield', axis=1)
    y = data['yield']
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=data['crop_type']
    )
    
    # Train the model
    model = YieldModel()
    model.fit(X_train, y_train)
    
    # Evaluate the model
    metrics = model.evaluate(X_test, y_test)
    print("\nModel evaluation metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Save the model
    model.save(model_save_path)
    print(f"\nModel saved to {model_save_path}")
    
    return model


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train a crop yield prediction model')
    parser.add_argument('--data', type=str, required=True, help='Path to training data CSV')
    parser.add_argument('--output', type=str, default='models/yield_model.pkl',
                      help='Path to save the trained model')
    
    args = parser.parse_args()
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    # Train and save the model
    train_yield_model(args.data, args.output)
