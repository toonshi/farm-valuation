"""Simple debug script for feature engineering."""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to path
project_root = Path().absolute().parent
sys.path.append(str(project_root))

# Import our feature engineering module
sys.path.append(str(project_root / 'src'))
from features.feature_engineering import KenyaFeatureEngineer

# Create a simple dataset
data = {
    'county': ['Nairobi', 'Nakuru', 'Mombasa'],
    'land_use_type': ['residential', 'agricultural', 'commercial'],
    'price_per_acre_millions': [50.0, 8.5, 35.0],
    'latitude': [-1.2921, -0.3031, -4.0435],
    'longitude': [36.8219, 36.0800, 39.6682],
    'soil_type': ['clay_loam', 'volcanic', 'sandy'],
    'elevation': [1795, 1850, 50],
    'rainfall': [900, 1100, 1050],
    'temperature': [25.0, 22.0, 28.0]
}

df = pd.DataFrame(data)
df['price_per_acre'] = df['price_per_acre_millions'] * 1_000_000

print("=== Sample Data ===")
print(df)

# Initialize feature engineer
print("\nInitializing KenyaFeatureEngineer...")
feature_engineer = KenyaFeatureEngineer()

# Test geographic features
print("\nAdding geographic features...")
df_geo = feature_engineer.add_geographic_features(df.copy())
print("Added columns:", [col for col in df_geo.columns if col not in df.columns])

# Test soil features
print("\nAdding soil features...")
df_soil = feature_engineer.add_soil_features(df.copy())
print("Added columns:", [col for col in df_soil.columns if col not in df.columns])

# Test agro-ecological zone
print("\nAdding agro-ecological zone...")
df_agro = feature_engineer.add_agro_ecological_zone(df.copy())
print("Agro-ecological zones:", df_agro['agro_ecological_zone'].tolist())

print("\n=== Debug Complete ===")
