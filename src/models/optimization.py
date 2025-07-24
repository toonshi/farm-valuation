"""
Model Optimization and Fine-tuning Module

This module provides utilities for hyperparameter optimization, feature engineering,
and model fine-tuning for the land valuation and crop yield prediction models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import make_scorer, mean_squared_error, r2_score
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
import joblib
import mlflow
from datetime import datetime
import holidays
from geopy.distance import geodesic
import logging
from typing import Dict, List, Union, Tuple, Optional

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Custom scorers
neg_mse_scorer = make_scorer(mean_squared_error, greater_is_better=False)
r2_scorer = make_scorer(r2_score)

class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    """Custom feature engineering transformer for temporal and spatial features"""
    
    def __init__(self, add_temporal: bool = True, add_spatial: bool = True):
        self.add_temporal = add_temporal
        self.add_spatial = add_spatial
        self.ke_holidays = holidays.Ke()  # Kenya holidays
        
    def fit(self, X: pd.DataFrame, y=None):
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        
        # Ensure date is in datetime format
        if 'date' in X.columns:
            X['date'] = pd.to_datetime(X['date'])
            
            if self.add_temporal:
                # Temporal features
                X['year'] = X['date'].dt.year
                X['month'] = X['date'].dt.month
                X['day_of_year'] = X['date'].dt.dayofyear
                X['is_weekend'] = X['date'].dt.weekday >= 5
                X['is_holiday'] = X['date'].apply(lambda x: x in self.ke_holidays)
                X['quarter'] = X['date'].dt.quarter
        
        if self.add_spatial and 'latitude' in X.columns and 'longitude' in X.columns:
            # Spatial features - distance to major cities (Nairobi, Mombasa, Kisumu, Nakuru)
            major_cities = {
                'nairobi': (-1.2921, 36.8219),
                'mombasa': (-4.0435, 39.6682),
                'kisumu': (-0.1022, 34.7617),
                'nakuru': (-0.3031, 36.0800)
            }
            
            def calculate_distance(row, city_coords):
                return geodesic((row['latitude'], row['longitude']), city_coords).km
            
            for city, coords in major_cities.items():
                X[f'distance_to_{city}'] = X.apply(
                    lambda row: calculate_distance(row, coords), axis=1
                )
        
        # Drop the original date column if it exists
        if 'date' in X.columns:
            X = X.drop('date', axis=1)
            
        return X

class ModelOptimizer:
    """Class for hyperparameter optimization and model fine-tuning"""
    
    def __init__(self, model_type: str = 'random_forest', random_state: int = 42):
        """
        Initialize the model optimizer
        
        Args:
            model_type: Type of model to optimize ('random_forest', 'xgboost', 'gradient_boosting')
            random_state: Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.best_params_ = None
        self.best_score_ = None
        self.best_estimator_ = None
        self.cv_results_ = None
        
        # Define model-specific parameter grids
        self.param_grids = {
            'random_forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': ['sqrt', 'log2'],
                'bootstrap': [True, False]
            },
            'xgboost': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 9],
                'learning_rate': [0.01, 0.1, 0.3],
                'subsample': [0.8, 1.0],
                'colsample_bytree': [0.8, 1.0],
                'gamma': [0, 0.1, 0.2]
            },
            'gradient_boosting': {
                'n_estimators': [100, 200],
                'learning_rate': [0.01, 0.1, 0.3],
                'max_depth': [3, 5, 7],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2, 4],
                'subsample': [0.8, 1.0]
            }
        }
        
    def optimize_hyperparameters(
        self, 
        X: Union[pd.DataFrame, np.ndarray], 
        y: Union[pd.Series, np.ndarray],
        cv: int = 5,
        n_iter: int = 20,
        scoring: str = 'neg_mean_squared_error',
        n_jobs: int = -1,
        verbose: int = 1
    ) -> Dict:
        """
        Perform hyperparameter optimization using RandomizedSearchCV
        
        Args:
            X: Feature matrix
            y: Target vector
            cv: Number of cross-validation folds
            n_iter: Number of parameter settings that are sampled
            scoring: Scoring metric to optimize
            n_jobs: Number of jobs to run in parallel
            verbose: Controls the verbosity
            
        Returns:
            Dictionary containing optimization results
        """
        # Create base model
        if self.model_type == 'random_forest':
            model = RandomForestRegressor(random_state=self.random_state)
        elif self.model_type == 'xgboost':
            model = XGBRegressor(random_state=self.random_state, n_jobs=n_jobs)
        elif self.model_type == 'gradient_boosting':
            model = GradientBoostingRegressor(random_state=self.random_state)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Get parameter grid for the selected model
        param_dist = self.param_grids.get(self.model_type, {})
        
        # Create feature engineering pipeline
        pipeline = Pipeline([
            ('features', FeatureEngineeringTransformer()),
            ('model', model)
        ])
        
        # Adjust param grid for pipeline
        param_grid = {f'model__{k}': v for k, v in param_dist.items()}
        
        # Perform randomized search
        random_search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=verbose,
            random_state=self.random_state,
            return_train_score=True
        )
        
        # Fit the model
        random_search.fit(X, y)
        
        # Store results
        self.best_params_ = random_search.best_params_
        self.best_score_ = random_search.best_score_
        self.best_estimator_ = random_search.best_estimator_
        self.cv_results_ = random_search.cv_results_
        
        # Log results
        logger.info(f"Best parameters: {self.best_params_}")
        logger.info(f"Best {scoring} score: {self.best_score_:.4f}")
        
        return {
            'best_params': self.best_params_,
            'best_score': self.best_score_,
            'best_estimator': self.best_estimator_,
            'cv_results': self.cv_results_
        }
    
    def log_to_mlflow(
        self, 
        experiment_name: str = "land_value_optimization",
        run_name: Optional[str] = None
    ) -> None:
        """
        Log optimization results to MLflow
        
        Args:
            experiment_name: Name of the MLflow experiment
            run_name: Optional name for the run
        """
        if self.best_params_ is None:
            raise ValueError("No optimization results to log. Run optimize_hyperparameters first.")
        
        # Set up MLflow
        mlflow.set_experiment(experiment_name)
        
        # Create run name if not provided
        if run_name is None:
            run_name = f"{self.model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        with mlflow.start_run(run_name=run_name):
            # Log parameters
            mlflow.log_params(self.best_params_)
            
            # Log metrics
            mlflow.log_metric("best_score", self.best_score_)
            
            # Log model
            mlflow.sklearn.log_model(self.best_estimator_, "model")
            
            # Log additional information
            mlflow.set_tag("model_type", self.model_type)
            mlflow.set_tag("optimization_complete", True)
            
            logger.info(f"Logged optimization results to MLflow run: {run_name}")
    
    def save_best_model(self, filepath: str) -> None:
        """
        Save the best estimator to disk
        
        Args:
            filepath: Path to save the model
        """
        if self.best_estimator_ is None:
            raise ValueError("No optimized model to save. Run optimize_hyperparameters first.")
        
        joblib.dump(self.best_estimator_, filepath)
        logger.info(f"Saved best model to {filepath}")

class EnsembleModel:
    """Class for creating ensemble models"""
    
    def __init__(self, models: List[Tuple[str, object]], weights: List[float] = None):
        """
        Initialize the ensemble model
        
        Args:
            models: List of (name, model) tuples
            weights: Optional list of weights for each model
        """
        self.models = models
        self.weights = weights if weights else [1.0/len(models)] * len(models)
        
    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """Fit all models in the ensemble"""
        for name, model in self.models:
            logger.info(f"Training model: {name}")
            model.fit(X, y)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions using the ensemble"""
        predictions = np.zeros(X.shape[0])
        total_weight = sum(self.weights)
        
        for (_, model), weight in zip(self.models, self.weights):
            predictions += model.predict(X) * (weight / total_weight)
            
        return predictions
    
    def score(self, X: pd.DataFrame, y: pd.Series, metric: callable = r2_score) -> float:
        """Score the ensemble using the specified metric"""
        y_pred = self.predict(X)
        return metric(y, y_pred)

def create_feature_engineering_pipeline() -> Pipeline:
    """Create a feature engineering pipeline"""
    return Pipeline([
        ('features', FeatureEngineeringTransformer()),
        # Add additional feature engineering steps here
    ])

def create_model_pipeline(model_type: str = 'random_forest', **model_params) -> Pipeline:
    """
    Create a model pipeline with feature engineering
    
    Args:
        model_type: Type of model to create ('random_forest', 'xgboost', 'gradient_boosting')
        **model_params: Additional parameters for the model
        
    Returns:
        A scikit-learn pipeline with feature engineering and model
    """
    # Create base model
    if model_type == 'random_forest':
        model = RandomForestRegressor(**model_params)
    elif model_type == 'xgboost':
        model = XGBRegressor(**model_params)
    elif model_type == 'gradient_boosting':
        model = GradientBoostingRegressor(**model_params)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Create pipeline
    pipeline = Pipeline([
        ('features', FeatureEngineeringTransformer()),
        ('model', model)
    ])
    
    return pipeline
