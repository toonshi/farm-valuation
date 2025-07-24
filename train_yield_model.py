"""
Train Crop Yield Prediction Models

This script trains and evaluates machine learning models
for predicting crop yields in Kenya.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path().absolute()
sys.path.append(str(project_root))

# Import the model trainer
from src.models.train_yield_model import main as train_yield_models

def main():
    """Run the crop yield model training pipeline."""
    print("=== Kenya Crop Yield Prediction Model Training ===\n")
    
    print("Starting model training...")
    return_code = train_yield_models()
    
    if return_code == 0:
        print("\n=== Model training completed successfully! ===")
    else:
        print("\n=== Model training failed. Check the logs for details. ===")
    
    return return_code

if __name__ == "__main__":
    sys.exit(main())
