"""
External Data Loader

This module handles loading and processing of external datasets from various sources
including Hugging Face, Kili Technology, UK Government, and Kenya's Ministry of Agriculture.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Union
import requests
import json
from pathlib import Path
import logging
from datasets import load_dataset
import geopandas as gpd
from io import StringIO, BytesIO
import zipfile

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ExternalDataLoader:
    """Class to load and process external datasets"""
    
    def __init__(self, data_dir: str = "data/external"):
        """
        Initialize the data loader
        
        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # API endpoints and configurations
        self.config = {
            'kenya_agriculture': {
                'url': 'https://kilimodata.statistics.go.ke/dataset.json',
                'format': 'json',
                'params': {
                    'resource_id': 'e9d9c358-8b8f-4cb7-9c3b-5a3f5b3b3b3b',
                    'limit': 1000
                }
            },
            'uk_farm_stock': {
                'url': 'https://www.gov.uk/government/publications/farm-stock-valuation-hs232-self-assessment-helpsheet',
                'format': 'html',
                'tables': [0]  # Index of tables to extract
            },
            'huggingface_datasets': [
                'agriculture_vision',
                'crop_health'
            ]
        }
    
    def load_kenya_agriculture_data(self) -> pd.DataFrame:
        """Load agricultural data from Kenya's Ministry of Agriculture"""
        try:
            logger.info("Fetching Kenya agriculture data...")
            response = requests.get(
                self.config['kenya_agriculture']['url'],
                params=self.config['kenya_agriculture']['params']
            )
            response.raise_for_status()
            
            data = response.json()
            df = pd.DataFrame(data['result']['records'])
            
            # Save raw data
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            df.to_csv(self.data_dir / f'kenya_agriculture_{timestamp}.csv', index=False)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading Kenya agriculture data: {e}")
            return pd.DataFrame()
    
    def load_uk_farm_stock_data(self) -> pd.DataFrame:
        """Load farm stock valuation data from UK Government"""
        try:
            logger.info("Fetching UK farm stock valuation data...")
            response = requests.get(self.config['uk_farm_stock']['url'])
            response.raise_for_status()
            
            # Parse HTML tables
            tables = pd.read_html(response.text)
            df = pd.concat([tables[i] for i in self.config['uk_farm_stock']['tables']])
            
            # Save raw data
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            df.to_csv(self.data_dir / f'uk_farm_stock_{timestamp}.csv', index=False)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading UK farm stock data: {e}")
            return pd.DataFrame()
    
    def load_huggingface_dataset(self, dataset_name: str) -> Dict:
        """Load dataset from Hugging Face"""
        try:
            logger.info(f"Loading {dataset_name} dataset from Hugging Face...")
            
            # Load dataset
            dataset = load_dataset(dataset_name)
            
            # Convert to pandas DataFrames
            data = {}
            for split in dataset.keys():
                data[split] = dataset[split].to_pandas()
                
                # Save to file
                file_path = self.data_dir / f"{dataset_name}_{split}.csv"
                data[split].to_csv(file_path, index=False)
                logger.info(f"Saved {split} split to {file_path}")
            
            return data
            
        except Exception as e:
            logger.error(f"Error loading {dataset_name} from Hugging Face: {e}")
            return {}
    
    def load_kili_technology_datasets(self) -> Dict[str, pd.DataFrame]:
        """Load datasets from Kili Technology's list of open-source datasets"""
        datasets = {}
        kili_datasets = [
            ('common_voice', 'mozilla-foundation/common_voice_11_0'),
            ('wikipedia', 'wikipedia'),
            ('bookcorpus', 'bookcorpus')
        ]
        
        for name, hf_name in kili_datasets:
            try:
                logger.info(f"Loading {name} dataset from Hugging Face...")
                dataset = load_dataset(hf_name)
                
                # Convert to pandas and store
                dfs = {}
                for split in dataset.keys():
                    # Take only a sample for memory efficiency
                    sample_size = min(1000, len(dataset[split]))
                    dfs[split] = dataset[split].select(range(sample_size)).to_pandas()
                    
                    # Save to file
                    file_path = self.data_dir / f"{name}_{split}.csv"
                    dfs[split].to_csv(file_path, index=False)
                
                datasets[name] = dfs
                
            except Exception as e:
                logger.error(f"Error loading {name} dataset: {e}")
        
        return datasets
    
    def process_and_merge_data(self) -> pd.DataFrame:
        """Process and merge all available external data"""
        all_data = []
        
        # 1. Load Kenya agriculture data
        kenya_agri = self.load_kenya_agriculture_data()
        if not kenya_agri.empty:
            kenya_agri['data_source'] = 'kenya_agriculture'
            all_data.append(kenya_agri)
        
        # 2. Load UK farm stock data
        uk_stock = self.load_uk_farm_stock_data()
        if not uk_stock.empty:
            uk_stock['data_source'] = 'uk_farm_stock'
            all_data.append(uk_stock)
        
        # 3. Load Hugging Face datasets
        for dataset_name in self.config['huggingface_datasets']:
            hf_data = self.load_huggingface_dataset(dataset_name)
            for split, df in hf_data.items():
                if not df.empty:
                    df['data_source'] = f"{dataset_name}_{split}"
                    all_data.append(df)
        
        # 4. Load Kili Technology datasets
        kili_data = self.load_kili_technology_datasets()
        for name, splits in kili_data.items():
            for split, df in splits.items():
                if not df.empty:
                    df['data_source'] = f"kili_{name}_{split}"
                    all_data.append(df)
        
        # Combine all data
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            
            # Save combined data
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = self.data_dir / f"combined_external_data_{timestamp}.csv"
            combined.to_csv(output_path, index=False)
            logger.info(f"Saved combined external data to {output_path}")
            
            return combined
        
        logger.warning("No external data was loaded successfully")
        return pd.DataFrame()

if __name__ == "__main__":
    loader = ExternalDataLoader()
    combined_data = loader.process_and_merge_data()
    
    if not combined_data.empty:
        print(f"Successfully loaded and combined {len(combined_data)} records from external sources")
        print("Available columns:", combined_data.columns.tolist())
