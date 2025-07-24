"""Test script for Kenya data collection."""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path().absolute().parent
sys.path.append(str(project_root))

print(f"Project root: {project_root}")
print("Python path:", sys.path)

# Try to import the KenyaDataCollector
try:
    from src.data import KenyaDataCollector
    print("Successfully imported KenyaDataCollector")
    
    # Initialize collector
    collector = KenyaDataCollector(data_dir="data/kenya")
    print("Initialized KenyaDataCollector")
    
    # Test data collection
    print("\nTesting data collection...")
    data = collector.collect_all(force_refresh=True)
    
    if data:
        print("\nSuccessfully collected data:")
        for name, df in data.items():
            print(f"- {name}: {len(df)} rows")
            print(df.head())
    else:
        print("No data was collected")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
