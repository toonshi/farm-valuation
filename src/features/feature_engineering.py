"""
Feature Engineering for Kenya Land Value Prediction

This module contains functions for feature engineering and preprocessing
of Kenya-specific agricultural and land data.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from geopy.distance import geodesic

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KenyaFeatureEngineer:
    """Feature engineering for Kenya land value prediction."""
    
    def __init__(self):
        # Major cities in Kenya with coordinates (latitude, longitude)
        self.major_cities = {
            'nairobi': (-1.2921, 36.8219),
            'mombasa': (-4.0435, 39.6682),
            'kisumu': (-0.1022, 34.7617),
            'nakuru': (-0.3031, 36.0800),
            'eldoret': (0.5143, 35.2698),
            'thika': (-1.0333, 37.0833),
            'kitale': (1.0167, 35.0),
            'malindi': (-3.2167, 40.1167),
            'garissa': (-0.4536, 39.6401),
            'kakamega': (0.2833, 34.7500)
        }
        
        # Soil productivity scores (0-1)
        self.soil_productivity = {
            'volcanic': 0.9, 'clay_loam': 0.8, 'silty_loam': 0.75,
            'loam': 0.7, 'sandy_loam': 0.6, 'clay': 0.5,
            'sandy': 0.4, 'black_cotton': 0.65, 'red_soil': 0.7
        }
        
        # Infrastructure quality scores by county
        self.county_infrastructure = {
            'nairobi': 0.9, 'mombasa': 0.85, 'kisumu': 0.75,
            'nakuru': 0.7, 'eldoret': 0.65, 'thika': 0.6,
            'kitale': 0.55, 'malindi': 0.5, 'garissa': 0.4, 'kakamega': 0.45
        }
    
    def add_geographic_features(self, df):
        """Add geographic features like distances to major cities."""
        logger.info("Adding geographic features...")
        
        # Ensure we have latitude and longitude
        if 'latitude' not in df.columns or 'longitude' not in df.columns:
            raise ValueError("DataFrame must contain 'latitude' and 'longitude' columns")
        
        # Add distance to each major city
        for city, (lat, lon) in self.major_cities.items():
            df[f'distance_to_{city}_km'] = df.apply(
                lambda row: geodesic((row['latitude'], row['longitude']), (lat, lon)).km,
                axis=1
            )
        
        return df
    
    def add_agro_ecological_zone(self, df):
        """Add agro-ecological zone based on location and climate."""
        logger.info("Adding agro-ecological zone...")
        
        def get_agro_zone(row):
            altitude = row.get('elevation', 0)
            rainfall = row.get('rainfall', 800)  # mm/year
            
            if altitude > 1800:
                return 'Highland' if rainfall > 1000 else 'Semi-Arid Highland'
            elif altitude > 1200:
                return 'Midland' if rainfall > 800 else 'Semi-Arid Lowland'
            else:
                return 'Lowland' if rainfall > 600 else 'Arid'
        
        df['agro_ecological_zone'] = df.apply(get_agro_zone, axis=1)
        return df
    
    def add_soil_features(self, df):
        """Add soil-related features."""
        logger.info("Adding soil features...")
        
        if 'soil_type' in df.columns:
            # Add soil productivity score
            df['soil_productivity'] = df['soil_type'].str.lower().map(
                lambda x: self.soil_productivity.get(x, 0.5)
            )
            
            # Add binary features for soil types
            for soil_type in self.soil_productivity.keys():
                df[f'soil_{soil_type}'] = df['soil_type'].str.lower().apply(
                    lambda x: 1 if soil_type in str(x).lower() else 0
                )
        
        return df
    
    def add_infrastructure_features(self, df):
        """Add infrastructure-related features."""
        logger.info("Adding infrastructure features...")
        
        # Add county infrastructure score if county is available
        if 'county' in df.columns:
            df['county_infrastructure_score'] = df['county'].str.lower().map(
                lambda x: self.county_infrastructure.get(x.lower(), 0.5)
            )
        
        # Add binary features for infrastructure
        for infra in ['electricity', 'water', 'road', 'school', 'hospital']:
            if f'has_{infra}' in df.columns:
                df[f'has_{infra}'] = df[f'has_{infra}'].astype(int)
        
        return df
    
    def add_climate_features(self, df):
        """Add climate-related features."""
        logger.info("Adding climate features...")
        
        # Add growing degree days (simplified)
        if 'temperature' in df.columns:
            base_temp = 10  # Base temperature for crop growth in Celsius
            df['growing_degree_days'] = df['temperature'].apply(
                lambda x: max(0, x - base_temp)
            )
        
        # Add climate stress indicator
        if 'rainfall' in df.columns and 'temperature' in df.columns:
            df['climate_stress'] = df.apply(
                lambda row: 1 if (row['temperature'] > 30 or row['rainfall'] < 500) else 0,
                axis=1
            )
        
        return df
    
    def add_temporal_features(self, df, date_column=None):
        """Add temporal features if a date column is available."""
        if date_column and date_column in df.columns:
            logger.info("Adding temporal features...")
            
            # Convert to datetime if not already
            if not pd.api.types.is_datetime64_any_dtype(df[date_column]):
                df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
            
            # Extract temporal features
            if pd.api.types.is_datetime64_any_dtype(df[date_column]):
                df[f'{date_column}_year'] = df[date_column].dt.year
                df[f'{date_column}_month'] = df[date_column].dt.month
                df[f'{date_column}_quarter'] = df[date_column].dt.quarter
                
                # Add season (Kenya has two main growing seasons)
                def get_kenya_season(month):
                    if month in [3, 4, 5]:  # Long rains
                        return 'Long Rains'
                    elif month in [10, 11]:  # Short rains
                        return 'Short Rains'
                    else:
                        return 'Dry Season'
                
                df['season'] = df[date_column].dt.month.apply(get_kenya_season)
        
        return df
    
    def create_preprocessing_pipeline(self, numeric_features, categorical_features):
        """Create a preprocessing pipeline for the data."""
        logger.info("Creating preprocessing pipeline...")
        
        # Numeric features pipeline
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        # Categorical features pipeline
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
        
        return preprocessor
    
    def process_data(self, df, target_column=None, date_column=None):
        """Process the input DataFrame with all feature engineering steps."""
        logger.info("Starting feature engineering...")
        
        # Make a copy of the input DataFrame
        df_processed = df.copy()
        
        # Apply all feature engineering steps
        feature_steps = [
            self.add_geographic_features,
            self.add_agro_ecological_zone,
            self.add_soil_features,
            self.add_infrastructure_features,
            self.add_climate_features,
            lambda x: self.add_temporal_features(x, date_column)
        ]
        
        for step in feature_steps:
            try:
                df_processed = step(df_processed)
            except Exception as e:
                logger.warning(f"Skipping step {step.__name__} due to error: {e}")
        
        # Identify numeric and categorical features
        numeric_features = df_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = df_processed.select_dtypes(include=['object']).columns.tolist()
        
        # Remove target column from features if specified
        if target_column and target_column in numeric_features:
            numeric_features.remove(target_column)
        
        logger.info(f"Identified {len(numeric_features)} numeric and {len(categorical_features)} categorical features")
        
        # Create preprocessing pipeline
        preprocessor = self.create_preprocessing_pipeline(numeric_features, categorical_features)
        
        return {
            'data': df_processed,
            'preprocessor': preprocessor,
            'numeric_features': numeric_features,
            'categorical_features': categorical_features
        }
