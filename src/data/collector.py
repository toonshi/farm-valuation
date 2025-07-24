"""Kenya-specific data collection and processing."""

import os
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
import pandas as pd
from .scrapers import (
    KNBS_Scraper,
    FAOKenyaScraper,
    KenyaOpenDataScraper,
    HuggingFaceDataLoader,
    ScrapedData
)
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KenyaDataCollector:
    """Collects and processes Kenya-specific agricultural and land data."""
    
    def __init__(self, data_dir: str = "data/kenya"):
        """Initialize the data collector.
        
        Args:
            data_dir: Directory to save collected data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize scrapers
        self.scrapers = {
            'knbs': KNBS_Scraper(),
            'fao': FAOKenyaScraper(),
            'opendata': KenyaOpenDataScraper()
        }
        
        # Data cache
        self._data_cache: Dict[str, pd.DataFrame] = {}
    
    def collect_all(self, force_refresh: bool = False) -> Dict[str, pd.DataFrame]:
        """Collect data from all available sources.
        
        Args:
            force_refresh: If True, force refresh even if cached data exists
            
        Returns:
            Dictionary of collected data
        """
        results = {}
        
        try:
            # 1. Get data from KNBS
            knbs_data = self.get_knbs_data(force_refresh=force_refresh)
            if knbs_data is not None:
                results['knbs_agriculture'] = knbs_data
            
            # 2. Get data from FAO
            fao_data = self.get_fao_data(force_refresh=force_refresh)
            if fao_data is not None:
                results['fao_crop_production'] = fao_data
            
            # 3. Get land price data
            land_data = self.get_land_price_data(force_refresh=force_refresh)
            if land_data is not None:
                results['land_prices'] = land_data
            
            # 4. Get data from Hugging Face
            hf_data = self.get_huggingface_data(force_refresh=force_refresh)
            if hf_data is not None:
                results['huggingface_agriculture'] = hf_data
            
            # 5. Process and combine data
            combined_data = self.process_and_combine_data(results)
            if combined_data is not None:
                results['combined_agriculture'] = combined_data
                
                # Save combined data
                combined_path = self.data_dir / "combined_agriculture_data.csv"
                combined_data.to_csv(combined_path, index=False)
                logger.info(f"Saved combined data to {combined_path}")
            
            return results
            
        except Exception as e:
            logger.error(f"Error during data collection: {e}")
            raise
    
    def get_knbs_data(self, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get agricultural data from KNBS."""
        cache_file = self.data_dir / "knbs_agriculture.csv"
        
        if not force_refresh and cache_file.exists():
            logger.info("Loading KNBS data from cache")
            return pd.read_csv(cache_file)
        
        try:
            with self.scrapers['knbs'] as scraper:
                result = scraper.get_agricultural_data()
                if result is not None:
                    df = result.to_dataframe()
                    df.to_csv(cache_file, index=False)
                    return df
        except Exception as e:
            logger.error(f"Error getting KNBS data: {e}")
        
        return None
    
    def get_fao_data(self, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get crop production data from FAO."""
        cache_file = self.data_dir / "fao_crop_production.csv"
        
        if not force_refresh and cache_file.exists():
            logger.info("Loading FAO data from cache")
            return pd.read_csv(cache_file)
        
        try:
            with self.scrapers['fao'] as scraper:
                result = scraper.get_crop_production()
                if result is not None:
                    df = result.to_dataframe()
                    df.to_csv(cache_file, index=False)
                    return df
        except Exception as e:
            logger.error(f"Error getting FAO data: {e}")
        
        return None
    
    def get_land_price_data(self, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get land price data from Kenya Open Data."""
        cache_file = self.data_dir / "land_prices.csv"
        
        if not force_refresh and cache_file.exists():
            logger.info("Loading land price data from cache")
            return pd.read_csv(cache_file)
        
        try:
            with self.scrapers['opendata'] as scraper:
                result = scraper.get_land_prices()
                if result is not None:
                    df = result.to_dataframe()
                    df.to_csv(cache_file, index=False)
                    return df
        except Exception as e:
            logger.error(f"Error getting land price data: {e}")
        
        return None
    
    def get_huggingface_data(self, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get Kenya agriculture data from Hugging Face."""
        cache_file = self.data_dir / "huggingface_agriculture.csv"
        
        if not force_refresh and cache_file.exists():
            logger.info("Loading Hugging Face data from cache")
            return pd.read_csv(cache_file)
        
        try:
            df = HuggingFaceDataLoader.load_kenya_agriculture_dataset()
            if df is not None:
                df.to_csv(cache_file, index=False)
                return df
        except Exception as e:
            logger.error(f"Error getting Hugging Face data: {e}")
        
        return None
    
    def process_and_combine_data(self, data_dict: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
        """Process and combine data from different sources."""
        try:
            # Start with land prices if available
            if 'land_prices' in data_dict:
                df = data_dict['land_prices'].copy()
                # Add a source column
                df['source'] = 'kenya_opendata'
                return df
                
            # If no data is available, return None
            return None
            
        except Exception as e:
            logger.error(f"Error combining data: {e}")
            return None
    
    def get_combined_data(self, force_refresh: bool = False) -> Optional[pd.DataFrame]:
        """Get the combined dataset, collecting data if necessary."""
        combined_file = self.data_dir / "combined_agriculture_data.csv"
        
        if not force_refresh and combined_file.exists():
            logger.info("Loading combined data from cache")
            return pd.read_csv(combined_file)
        
        # If combined file doesn't exist, collect all data
        self.collect_all(force_refresh=force_refresh)
        
        if combined_file.exists():
            return pd.read_csv(combined_file)
        
        return None

def main():
    """Main function to run the data collection."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Collect Kenya agricultural data')
    parser.add_argument('--refresh', action='store_true', help='Force refresh all data')
    parser.add_argument('--output', type=str, default='data/kenya', help='Output directory')
    
    args = parser.parse_args()
    
    # Initialize and run collector
    collector = KenyaDataCollector(data_dir=args.output)
    results = collector.collect_all(force_refresh=args.refresh)
    
    print(f"\nCollected data from {len(results)} sources:")
    for name, df in results.items():
        print(f"- {name}: {len(df)} rows")
    
    # Save metadata
    metadata = {
        'last_updated': time.time(),
        'sources': list(results.keys()),
        'data_dir': str(collector.data_dir.absolute())
    }
    
    with open(collector.data_dir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nData collection complete. Metadata saved to {collector.data_dir / 'metadata.json'}")

if __name__ == "__main__":
    main()
