"""
Kenya Agriculture Data Collection Script

This script collects Kenya-specific agricultural and land data from various sources,
processes it, and saves it for model training.
"""

import os
import sys
import json
import logging
from pathlib import Path
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('data_collection.log')
    ]
)
logger = logging.getLogger(__name__)

# Add project root to path
project_root = Path(__file__).parent.absolute()
sys.path.append(str(project_root))

# Sample data for demonstration
SAMPLE_LAND_DATA = [
    {
        'county': 'Nairobi',
        'land_use_type': 'residential',
        'price_per_acre_millions': 50.0,
        'latitude': -1.2921,
        'longitude': 36.8219,
        'soil_type': 'clay_loam',
        'elevation': 1795,
        'rainfall': 900,
        'temperature': 25.0
    },
    {
        'county': 'Nakuru',
        'land_use_type': 'agricultural',
        'price_per_acre_millions': 8.5,
        'latitude': -0.3031,
        'longitude': 36.0800,
        'soil_type': 'volcanic',
        'elevation': 1850,
        'rainfall': 1100,
        'temperature': 22.0
    },
    # Add more sample data as needed
]

def setup_directories():
    """Create necessary directories if they don't exist."""
    directories = {
        'data': project_root / 'data',
        'raw_data': project_root / 'data' / 'raw',
        'processed_data': project_root / 'data' / 'processed',
        'reports': project_root / 'reports',
        'figures': project_root / 'reports' / 'figures'
    }
    
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {path}")
    
    return directories

def generate_sample_data():
    """Generate sample data for demonstration purposes."""
    import pandas as pd
    
    logger.info("Generating sample data...")
    df = pd.DataFrame(SAMPLE_LAND_DATA)
    
    # Add some derived features
    df['price_per_acre'] = df['price_per_acre_millions'] * 1_000_000
    df['infrastructure_quality'] = df['county'].map({
        'Nairobi': 'high',
        'Nakuru': 'medium',
        'Mombasa': 'high',
        'Kisumu': 'medium',
        'Eldoret': 'medium',
    }).fillna('low')
    
    return {'land_prices': df}

def save_data(data, output_dir):
    """Save data to CSV files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = []
    for name, df in data.items():
        filename = output_dir / f"{name}_{datetime.now().strftime('%Y%m%d')}.csv"
        df.to_csv(filename, index=False)
        saved_files.append(filename)
        logger.info(f"Saved {filename} with {len(df)} rows")
    
    return saved_files

def main():
    """Main function to run the data collection process."""
    try:
        logger.info("Starting Kenya agriculture data collection")
        
        # Set up directories
        dirs = setup_directories()
        
        # Generate sample data (in a real scenario, this would fetch from APIs)
        data = generate_sample_data()
        
        # Save the data
        saved_files = save_data(data, dirs['processed_data'])
        
        logger.info("\nData collection complete!")
        logger.info("\nSaved files:")
        for file in saved_files:
            logger.info(f"- {file}")
            
        return 0
        
    except Exception as e:
        logger.error(f"Error during data collection: {e}", exc_info=True)
        return 1

if __name__ == "__main__":
    sys.exit(main())
