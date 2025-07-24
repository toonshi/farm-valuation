"""
Test script for external data loading functionality.
"""

import os
import sys
import unittest
import pandas as pd
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.external_data_loader import ExternalDataLoader

class TestExternalDataLoading(unittest.TestCase):
    """Test cases for external data loading functionality."""
    
    def setUp(self):
        """Set up test environment."""
        self.test_data_dir = Path("tests/test_data/external")
        self.test_data_dir.mkdir(parents=True, exist_ok=True)
        self.loader = ExternalDataLoader(data_dir=str(self.test_data_dir))
        
        # Sample data for mocking responses
        self.sample_kenya_data = {
            'result': {
                'records': [
                    {'year': '2023', 'county': 'Nairobi', 'crop': 'Maize', 'yield': 25.5},
                    {'year': '2023', 'county': 'Nakuru', 'crop': 'Wheat', 'yield': 18.2}
                ]
            }
        }
        
        self.sample_uk_data = """
        <html>
            <table>
                <tr><th>Livestock</th><th>Average Value (£)</th></tr>
                <tr><td>Dairy Cow</td><td>1,200</td></tr>
                <tr><td>Beef Cow</td><td>1,000</td></tr>
            </table>
        </html>
        """
    
    @patch('requests.get')
    def test_load_kenya_agriculture_data(self, mock_get):
        """Test loading Kenya agriculture data."""
        # Mock the API response
        mock_response = MagicMock()
        mock_response.json.return_value = self.sample_kenya_data
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        # Call the method
        df = self.loader.load_kenya_agriculture_data()
        
        # Assertions
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        self.assertEqual(len(df), 2)
        self.assertIn('county', df.columns)
        self.assertIn('crop', df.columns)
        self.assertIn('yield', df.columns)
        
        # Check if file was saved
        saved_files = list(self.test_data_dir.glob('kenya_agriculture_*.csv'))
        self.assertGreater(len(saved_files), 0)
    
    @patch('requests.get')
    def test_load_uk_farm_stock_data(self, mock_get):
        """Test loading UK farm stock data."""
        # Mock the HTML response
        mock_response = MagicMock()
        mock_response.text = self.sample_uk_data
        mock_response.raise_for_status.return_value = None
        mock_get.return_value = mock_response
        
        # Call the method
        df = self.loader.load_uk_farm_stock_data()
        
        # Assertions
        self.assertIsInstance(df, pd.DataFrame)
        self.assertFalse(df.empty)
        self.assertIn('Livestock', df.columns)
        self.assertIn('Average Value (£)', df.columns)
        
        # Check if file was saved
        saved_files = list(self.test_data_dir.glob('uk_farm_stock_*.csv'))
        self.assertGreater(len(saved_files), 0)
    
    @patch('datasets.load_dataset')
    def test_load_huggingface_dataset(self, mock_load):
        """Test loading a dataset from Hugging Face."""
        # Mock the dataset
        mock_dataset = {
            'train': MagicMock(to_pandas=lambda: pd.DataFrame({'text': ['sample1', 'sample2']})),
            'test': MagicMock(to_pandas=lambda: pd.DataFrame({'text': ['test1', 'test2']}))
        }
        mock_load.return_value = mock_dataset
        
        # Call the method
        dataset_name = "test_dataset"
        result = self.loader.load_huggingface_dataset(dataset_name)
        
        # Assertions
        self.assertIsInstance(result, dict)
        self.assertIn('train', result)
        self.assertIn('test', result)
        self.assertEqual(len(result['train']), 2)
        self.assertEqual(len(result['test']), 2)
        
        # Check if files were saved
        train_file = self.test_data_dir / f"{dataset_name}_train.csv"
        test_file = self.test_data_dir / f"{dataset_name}_test.csv"
        self.assertTrue(train_file.exists())
        self.assertTrue(test_file.exists())
    
    @patch('datasets.load_dataset')
    def test_process_and_merge_data(self, mock_load):
        """Test the complete data processing pipeline."""
        # Mock the necessary methods
        with patch.object(self.loader, 'load_kenya_agriculture_data') as mock_kenya, \
             patch.object(self.loader, 'load_uk_farm_stock_data') as mock_uk, \
             patch.object(self.loader, 'load_huggingface_dataset') as mock_hf:
            
            # Setup return values
            mock_kenya.return_value = pd.DataFrame({
                'year': [2023],
                'county': ['Nairobi'],
                'data_source': ['kenya_agriculture']
            })
            
            mock_uk.return_value = pd.DataFrame({
                'Livestock': ['Cattle'],
                'Value': [1000],
                'data_source': ['uk_farm_stock']
            })
            
            mock_hf.return_value = {
                'train': pd.DataFrame({
                    'text': ['sample'],
                    'data_source': ['huggingface_train']
                })
            }
            
            # Call the method
            result = self.loader.process_and_merge_data()
            
            # Assertions
            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), 3)  # 1 from Kenya + 1 from UK + 1 from HF
            self.assertEqual(len(result['data_source'].unique()), 3)
            
            # Check if combined file was saved
            saved_files = list(self.test_data_dir.glob('combined_external_data_*.csv'))
            self.assertGreater(len(saved_files), 0)
    
    def tearDown(self):
        """Clean up test files."""
        # Remove all test files
        for file in self.test_data_dir.glob('*'):
            if file.is_file():
                file.unlink()
        
        # Remove the test directory if empty
        try:
            self.test_data_dir.rmdir()
        except OSError:
            pass

if __name__ == '__main__':
    unittest.main()
