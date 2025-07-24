"""Flask API for land valuation and yield prediction models."""

import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from geopy.geocoders import Nominatim
import requests

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load models
MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
LAND_VALUE_MODEL_PATH = os.path.join(MODELS_DIR, 'land_value_model.pkl')
YIELD_MODEL_PATH = os.path.join(MODELS_DIR, 'yield_model.pkl')

# Initialize models as None (will be loaded on first request)
land_value_model = None
yield_model = None

# Initialize geocoder
geolocator = Nominatim(user_agent="land_value_api")

# API keys (should be in .env in production)
OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY')
GOOGLE_MAPS_API_KEY = os.getenv('GOOGLE_MAPS_API_KEY')


def get_land_value_model():
    """Load the land value model if not already loaded."""
    global land_value_model
    if land_value_model is None and os.path.exists(LAND_VALUE_MODEL_PATH):
        land_value_model = joblib.load(LAND_VALUE_MODEL_PATH)
    return land_value_model


def get_yield_model():
    """Load the yield prediction model if not already loaded."""
    global yield_model
    if yield_model is None and os.path.exists(YIELD_MODEL_PATH):
        yield_model = joblib.load(YIELD_MODEL_PATH)
    return yield_model


def get_coordinates(address):
    """Get latitude and longitude from an address."""
    try:
        location = geolocator.geocode(address)
        if location:
            return location.latitude, location.longitude
    except Exception as e:
        print(f"Geocoding error: {e}")
    return None, None


def get_weather_data(lat, lon):
    """Get weather data from OpenWeatherMap API."""
    if not OPENWEATHER_API_KEY:
        return None, None
    
    try:
        url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            # Convert temperature to Celsius and precipitation to mm
            temp = data['main']['temp']
            # Get precipitation if available, otherwise 0
            precip = data.get('rain', {}).get('1h', 0) if 'rain' in data else 0
            return temp, precip
    except Exception as e:
        print(f"Weather API error: {e}")
    
    return None, None


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'land_value_model_loaded': get_land_value_model() is not None,
        'yield_model_loaded': get_yield_model() is not None
    })


@app.route('/api/predict/land-value', methods=['POST'])
def predict_land_value():
    """Predict land value based on input features."""
    data = request.get_json()
    
    # Validate required fields
    required_fields = ['latitude', 'longitude', 'land_size', 'crop_type']
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return jsonify({
            'error': f'Missing required fields: {", ".join(missing_fields)}'
        }), 400
    
    # Prepare input data
    try:
        # Create a DataFrame with the input data
        input_data = {
            'latitude': [float(data['latitude'])],
            'longitude': [float(data['longitude'])],
            'land_size': [float(data['land_size'])],
            'crop_type': [data['crop_type']],
            'crop_yield': [float(data.get('crop_yield', 0))]  # Default to 0 if not provided
        }
        
        # Get the model
        model = get_land_value_model()
        if model is None:
            return jsonify({'error': 'Land value model not available'}), 503
        
        # Make prediction
        prediction = model.predict(pd.DataFrame(input_data))
        
        # Format the response
        return jsonify({
            'predicted_value_per_acre': float(prediction[0]),
            'total_predicted_value': float(prediction[0] * input_data['land_size'][0]),
            'units': 'USD',
            'features_used': list(input_data.keys())
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/predict/yield', methods=['POST'])
def predict_yield():
    """Predict crop yield based on input features."""
    data = request.get_json()
    
    # Validate required fields
    required_fields = ['latitude', 'longitude', 'land_size', 'crop_type', 'soil_type', 'irrigation']
    missing_fields = [field for field in required_fields if field not in data]
    if missing_fields:
        return jsonify({
            'error': f'Missing required fields: {", ".join(missing_fields)}'
        }), 400
    
    try:
        # Get weather data if not provided
        lat = float(data['latitude'])
        lon = float(data['longitude'])
        
        # Use provided weather data or fetch if not available
        if 'temperature' not in data or 'precipitation' not in data:
            temp, precip = get_weather_data(lat, lon)
        else:
            temp = float(data['temperature'])
            precip = float(data['precipitation'])
        
        # Prepare input data
        input_data = {
            'latitude': [lat],
            'longitude': [lon],
            'land_size': [float(data['land_size'])],
            'crop_type': [data['crop_type']],
            'soil_type': [data['soil_type']],
            'irrigation': [bool(data['irrigation'])],
            'fertilizer_usage': [data.get('fertilizer_usage', 'medium')],
            'temperature': [temp if temp is not None else 20.0],  # Default to 20°C if not available
            'precipitation': [precip if precip is not None else 50.0]  # Default to 50mm if not available
        }
        
        # Get the model
        model = get_yield_model()
        if model is None:
            return jsonify({'error': 'Yield prediction model not available'}), 503
        
        # Make prediction
        prediction = model.predict(pd.DataFrame(input_data))
        
        # Format the response
        return jsonify({
            'predicted_yield_per_acre': float(prediction[0]),
            'total_predicted_yield': float(prediction[0] * input_data['land_size'][0]),
            'units': 'tons/acre',
            'features_used': list(input_data.keys())
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/geocode', methods=['GET'])
def geocode_address():
    """Convert address to coordinates."""
    address = request.args.get('address')
    if not address:
        return jsonify({'error': 'Address parameter is required'}), 400
    
    lat, lon = get_coordinates(address)
    if lat is None or lon is None:
        return jsonify({'error': 'Could not geocode the address'}), 404
    
    return jsonify({
        'latitude': lat,
        'longitude': lon,
        'address': address
    })


if __name__ == '__main__':
    # Create models directory if it doesn't exist
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Start the Flask app
    app.run(host='0.0.0.0', port=5000, debug=True)
