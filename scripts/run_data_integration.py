"""
Run External Data Integration Pipeline

This script executes the complete data integration pipeline to fetch, process,
and integrate external datasets with the existing data.
"""

import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_data_loader import ExternalDataLoader

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('logs/data_integration.log')
    ]
)
logger = logging.getLogger(__name__)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Run external data integration pipeline.')
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/external',
        help='Directory to store downloaded data (default: data/external)'
    )
    
    parser.add_argument(
        '--skip-download',
        action='store_true',
        help='Skip downloading data and use existing files'
    )
    
    parser.add_argument(
        '--force',
        action='store_true',
        help='Force download even if files exist'
    )
    
    return parser.parse_args()

def ensure_directories(data_dir: str):
    """Ensure all required directories exist."""
    paths = [
        data_dir,
        'data/processed',
        'data/raw',
        'logs',
        'models'
    ]
    
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)

def main():
    """Main function to run the data integration pipeline."""
    args = parse_arguments()
    
    # Ensure directories exist
    ensure_directories(args.data_dir)
    
    logger.info("Starting data integration pipeline")
    logger.info(f"Data directory: {os.path.abspath(args.data_dir)}")
    
    try:
        # Initialize data loader
        loader = ExternalDataLoader(data_dir=args.data_dir)
        
        # Process and merge all available external data
        logger.info("Processing and merging external data...")
        combined_data = loader.process_and_merge_data()
        
        if combined_data.empty:
            logger.warning("No data was processed. Check the logs for errors.")
            return
        
        # Log summary statistics
        logger.info(f"Successfully processed {len(combined_data)} records")
        logger.info(f"Data sources: {combined_data['data_source'].unique().tolist()}")
        logger.info("Sample data:")
        logger.info(combined_data.head().to_string())
        
        # Generate a summary report
        report_path = Path(args.data_dir) / 'data_integration_report.txt'
        with open(report_path, 'w') as f:
            f.write(f"Data Integration Report - {datetime.now()}\n")
            f.write("="*50 + "\n\n")
            f.write(f"Total records: {len(combined_data)}\n")
            f.write(f"Data sources: {combined_data['data_source'].unique().tolist()}\n\n")
            f.write("Column summary:\n")
            f.write(str(combined_data.dtypes) + "\n\n")
            f.write("Sample data (first 5 rows):\n")
            f.write(combined_data.head().to_string())
        
        logger.info(f"Integration complete! Report saved to {report_path}")
        
    except Exception as e:
        logger.error(f"Error in data integration pipeline: {str(e)}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
