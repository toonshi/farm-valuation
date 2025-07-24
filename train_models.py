"""
Train Land Value Prediction Models

This script trains and evaluates multiple machine learning models
for predicting land values in Kenya using the processed data.
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path().absolute()
sys.path.append(str(project_root))

# Import the model trainer
from src.models.train_land_value_model import main as train_models

def main():
    """Main function to run the model training pipeline."""
    print("=== Kenya Land Value Prediction Model Training ===\n")
    
    # Run the model training
    print("Starting model training...")
    return_code = train_models()
    
    if return_code == 0:
        print("\n=== Model training completed successfully! ===")
    else:
        print("\n=== Model training failed. Check the logs for details. ===")
    
    return return_code

if __name__ == "__main__":
    sys.exit(main())
