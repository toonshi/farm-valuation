"""
Kenya Agriculture Data Collection and Processing

This script collects and processes Kenya-specific agricultural data for land valuation
and crop yield prediction. It fetches data from various sources, processes it, and
saves the results for model training.
"""

import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)
pd.set_option('display.width', 1000)
sns.set_theme(style='whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# Add project root to path
project_root = Path().absolute().parent.parent
sys.path.append(str(project_root))

# Import our data collector
try:
    from src.data import KenyaDataCollector
except ImportError as e:
    print("Error importing KenyaDataCollector. Make sure you've installed the package correctly.")
    print(f"Error details: {e}")
    sys.exit(1)

def setup_directories():
    """Create necessary directories if they don't exist."""
    # Data directories
    data_dir = project_root / 'data'
    raw_data_dir = data_dir / 'raw'
    processed_data_dir = data_dir / 'processed'
    
    # Report directories
    reports_dir = project_root / 'reports'
    figures_dir = reports_dir / 'figures'
    
    # Create directories
    for directory in [raw_data_dir, processed_data_dir, reports_dir, figures_dir]:
        directory.mkdir(exist_ok=True, parents=True)
    
    return {
        'data': data_dir,
        'raw_data': raw_data_dir,
        'processed_data': processed_data_dir,
        'reports': reports_dir,
        'figures': figures_dir
    }

def collect_data(force_refresh=False):
    """Collect data from all available sources."""
    print("Initializing data collector...")
    collector = KenyaDataCollector(data_dir=str(dirs['raw_data']))
    
    print("\nCollecting data from all sources...")
    data = collector.collect_all(force_refresh=force_refresh)
    
    print("\nData collection complete. Available datasets:")
    for name, df in data.items():
        print(f"- {name}: {df.shape}")
    
    return data

def analyze_land_prices(land_prices, figures_dir):
    """Analyze and visualize land price data."""
    print("\nAnalyzing land price data...")
    
    # Basic statistics
    print("\nLand Price Statistics:")
    print(land_prices.describe())
    
    # Visualize land prices by county
    plt.figure(figsize=(14, 7))
    ax = sns.barplot(
        data=land_prices, 
        x='county', 
        y='price_per_acre_millions',
        palette='viridis'
    )
    plt.title('Average Land Prices by County (KES millions/acre)', fontsize=14)
    plt.xlabel('County', fontsize=12)
    plt.ylabel('Price (KES millions/acre)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the figure
    fig_path = figures_dir / 'land_prices_by_county.png'
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved land price visualization to: {fig_path}")
    plt.close()

def save_processed_data(data, processed_data_dir):
    """Save processed data to CSV files."""
    print("\nSaving processed data...")
    
    for name, df in data.items():
        output_path = processed_data_dir / f"{name}.csv"
        df.to_csv(output_path, index=False)
        print(f"- Saved {name} to {output_path}")
    
    print("\nAll data has been processed and saved.")

if __name__ == "__main__":
    # Set up directories
    dirs = setup_directories()
    
    # Collect data
    data = collect_data(force_refresh=False)
    
    # Analyze land prices if available
    if 'land_prices' in data:
        analyze_land_prices(data['land_prices'], dirs['figures'])
    
    # Save processed data
    save_processed_data(data, dirs['processed_data'])
    
    print("\nData processing complete!")
