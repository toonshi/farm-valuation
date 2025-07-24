"""
Run the Land Value and Crop Yield Prediction API
"""

import os
import sys
from pathlib import Path

# Add the project root to the Python path
project_root = Path(__file__).parent.absolute()
sys.path.insert(0, str(project_root))

# Import the app after setting up the path
from api import app

if __name__ == '__main__':
    # Create necessary directories
    (project_root / 'api' / 'static').mkdir(exist_ok=True)
    (project_root / 'api' / 'templates').mkdir(exist_ok=True)
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
