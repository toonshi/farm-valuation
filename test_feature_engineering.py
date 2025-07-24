"""
Test script for feature engineering pipeline.
"""

import sys
import os
import pandas as pd
from pathlib import Path

# Add project root to path
project_root = Path().absolute().parent
sys.path.append(str(project_root))

# Import our feature engineering module
from src.features.feature_engineering import KenyaFeatureEngineer

def load_data():
    """Load the sample data."""
    data_dir = project_root / 'data' / 'processed'
    data_files = list(data_dir.glob('*.csv'))
    
    if not data_files:
        print("No data files found in the processed directory.")
        # Create sample data if none exists
        print("Creating sample data for testing...")
        return pd.DataFrame({
            'county': ['Nairobi', 'Nakuru', 'Mombasa', 'Kisumu', 'Eldoret'],
            'land_use_type': ['residential', 'agricultural', 'commercial', 'residential', 'agricultural'],
            'price_per_acre_millions': [50.0, 8.5, 35.0, 12.0, 6.5],
            'latitude': [-1.2921, -0.3031, -4.0435, -0.1022, 0.5143],
            'longitude': [36.8219, 36.0800, 39.6682, 34.7617, 35.2698],
            'soil_type': ['clay_loam', 'volcanic', 'sandy', 'loam', 'black_cotton'],
            'elevation': [1795, 1850, 50, 1131, 2095],
            'rainfall': [900, 1100, 1050, 1200, 950],
            'temperature': [25.0, 22.0, 28.0, 23.5, 20.5],
            'has_electricity': [1, 1, 1, 1, 0],
            'has_water': [1, 1, 1, 1, 0],
            'has_road': [1, 1, 1, 1, 1],
            'has_school': [1, 1, 1, 1, 0],
            'has_hospital': [1, 1, 1, 1, 0]
        })
    
    # Load the first available data file
    data_file = data_files[0]
    print(f"Loading data from: {data_file}")
    
    try:
        df = pd.read_csv(data_file)
        print(f"Successfully loaded data with {len(df)} rows and {len(df.columns)} columns")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def main():
    """Main function to test the feature engineering pipeline."""
    print("=== Testing Feature Engineering Pipeline ===\n")
    
    # Load the data
    df = load_data()
    if df is None:
        print("No data available for testing. Please run the data collection script first.")
        return
    
    print("\n=== Original Data ===")
    print(f"Shape: {df.shape}")
    print("\nColumns:", df.columns.tolist())
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    
    # Initialize the feature engineer
    feature_engineer = KenyaFeatureEngineer()
    
    # Process the data
    print("\n=== Processing Data ===")
    # Calculate price_per_acre if it doesn't exist
    if 'price_per_acre' not in df.columns and 'price_per_acre_millions' in df.columns:
        df['price_per_acre'] = df['price_per_acre_millions'] * 1_000_000
    
    result = feature_engineer.process_data(df, target_column='price_per_acre')
    
    if result is None:
        print("Error processing data.")
        return
    
    # Get the processed data and preprocessor
    df_processed = result['data']
    preprocessor = result['preprocessor']
    
    print("\n=== Processed Data ===")
    print(f"Shape: {df_processed.shape}")
    print("\nNew columns:", [col for col in df_processed.columns if col not in df.columns])
    
    # Display some sample processed data
    print("\nSample processed data (first 5 rows):")
    # Display all columns in the output
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.max_colwidth', 30)
    
    # Show all rows if there are few, otherwise just the first 5
    n_rows = min(5, len(df_processed))
    print(df_processed.head(n_rows).to_string())
    
    # Show summary of new features
    new_columns = [col for col in df_processed.columns if col not in df.columns]
    if new_columns:
        print("\nNew features created:")
        for col in new_columns:
            dtype = df_processed[col].dtype
            sample = df_processed[col].iloc[0] if len(df_processed) > 0 else 'N/A'
            print(f"- {col} ({dtype}): Sample value = {sample}")
    
    # Show correlation with target if available
    if 'price_per_acre' in df_processed.columns:
        numeric_cols = df_processed.select_dtypes(include=['int64', 'float64']).columns
        if len(numeric_cols) > 1:  # More than just the target
            corr = df_processed[numeric_cols].corr()['price_per_acre'].sort_values(ascending=False)
            print("\nFeature correlation with price_per_acre:")
            print(corr.to_string())
    
    print("\n=== Feature Engineering Complete ===")

if __name__ == "__main__":
    main()
