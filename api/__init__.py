""
Land Value and Crop Yield Prediction API

This module initializes the Flask application and sets up the API endpoints.
"""

from flask import Flask, jsonify, request, render_template
import joblib
import numpy as np
import pandas as pd
import os
import json
from pathlib import Path
from .feedback import FeedbackSystem

# Initialize Flask app
app = Flask(__name__)

# Load models
MODEL_DIR = Path(__file__).parent.parent / 'models' / 'best'
LAND_MODEL_PATH = MODEL_DIR / 'land_value_model.pkl'
YIELD_MODEL_PATH = MODEL_DIR / 'yield_model.pkl'

# Load models if they exist
land_model = None
yield_model = None

if LAND_MODEL_PATH.exists():
    land_model = joblib.load(LAND_MODEL_PATH)
    print(f"Loaded land value model from {LAND_MODEL_PATH}")

if YIELD_MODEL_PATH.exists():
    yield_model = joblib.load(YIELD_MODEL_PATH)
    print(f"Loaded yield model from {YIELD_MODEL_PATH}")

# Sample counties and crops for the frontend
KENYA_COUNTIES = [
    'Nairobi', 'Mombasa', 'Kisumu', 'Nakuru', 'Eldoret',
    'Kakamega', 'Kisii', 'Meru', 'Nyeri', 'Machakos'
]

CROP_TYPES = [
    'Maize', 'Wheat', 'Beans', 'Potatoes', 'Tomatoes',
    'Tea', 'Coffee', 'Rice', 'Sorghum', 'Millet'
]

SOIL_TYPES = [
    'clay_loam', 'volcanic', 'sandy', 'loam', 'black_cotton'
]

@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html', 
                         counties=KENYA_COUNTIES,
                         crops=CROP_TYPES,
                         soil_types=SOIL_TYPES)

@app.route('/api/predict/land-value', methods=['POST'])
def predict_land_value():
    """Predict land value based on input features."""
    if not land_model:
        return jsonify({'error': 'Land value model not loaded'}), 500
    
    try:
        # Get input data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['county', 'land_use_type', 'size_acres', 'soil_type', 
                         'elevation', 'rainfall', 'temperature']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare features for prediction
        features = {
            'county': [data['county']],
            'land_use_type': [data['land_use_type']],
            'size_acres': [float(data['size_acres'])],
            'soil_type': [data['soil_type']],
            'elevation': [int(data['elevation'])],
            'rainfall': [int(data['rainfall'])],
            'temperature': [float(data['temperature'])],
            'has_electricity': [int(data.get('has_electricity', 0))],
            'has_water': [int(data.get('has_water', 0))],
            'has_road': [int(data.get('has_road', 1))],
            'has_school': [int(data.get('has_school', 0))],
            'has_hospital': [int(data.get('has_hospital', 0))]
        }
        
        # Create DataFrame
        df = pd.DataFrame(features)
        
        # Make prediction
        prediction = land_model.predict(df)[0]
        
        # Convert to millions for display
        prediction_millions = prediction / 1_000_000
        
        return jsonify({
            'prediction': prediction,
            'prediction_millions': round(prediction_millions, 2),
            'currency': 'KES',
            'unit': 'per acre'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/yield', methods=['POST'])
def predict_yield():
    """Predict crop yield based on input features."""
    if not yield_model:
        return jsonify({'error': 'Yield prediction model not loaded'}), 500
    
    try:
        # Get input data
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['county', 'crop', 'soil_type', 'elevation', 
                         'rainfall', 'temperature', 'area_ha']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Prepare features for prediction
        features = {
            'county': [data['county']],
            'crop': [data['crop']],
            'soil_type': [data['soil_type']],
            'elevation': [int(data['elevation'])],
            'rainfall': [int(data['rainfall'])],
            'temperature': [float(data['temperature'])],
            'area_ha': [float(data['area_ha'])],
            'irrigation': [int(data.get('irrigation', 0))],
            'fertilizer_kg_per_ha': [int(data.get('fertilizer_kg_per_ha', 0))]
        }
        
        # Create DataFrame
        df = pd.DataFrame(features)
        
        # Make prediction
        prediction = yield_model.predict(df)[0]
        
        return jsonify({
            'prediction': round(prediction, 2),
            'unit': 'kg/ha',
            'total_yield': round(prediction * float(data['area_ha']), 2),
            'total_unit': 'kg'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/counties', methods=['GET'])
def get_counties():
    """Get list of Kenya counties."""
    return jsonify(KENYA_COUNTIES)

@app.route('/api/crops', methods=['GET'])
def get_crops():
    """Get list of crop types."""
    return jsonify(CROP_TYPES)

@app.route('/api/soil-types', methods=['GET'])
def get_soil_types():
    """Get list of soil types."""
    return jsonify(SOIL_TYPES)

@app.route('/api/feedback/land-value', methods=['POST'])
def submit_land_value_feedback():
    """Submit feedback for a land value prediction."""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['actual_value', 'feedback_type', 'model_input', 'model_output']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Save feedback
        success = FeedbackSystem.save_land_value_feedback(
            actual_value=float(data['actual_value']),
            feedback_type=data['feedback_type'],
            model_input=data['model_input'],
            model_output=data['model_output'],
            user_notes=data.get('user_notes', '')
        )
        
        if success:
            return jsonify({'status': 'success', 'message': 'Feedback submitted successfully'})
        else:
            return jsonify({'error': 'Failed to save feedback'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback/yield', methods=['POST'])
def submit_yield_feedback():
    """Submit feedback for a crop yield prediction."""
    try:
        data = request.get_json()
        
        # Validate required fields
        required_fields = ['actual_yield', 'feedback_type', 'model_input', 'model_output']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Save feedback
        success = FeedbackSystem.save_yield_feedback(
            actual_yield=float(data['actual_yield']),
            feedback_type=data['feedback_type'],
            model_input=data['model_input'],
            model_output=data['model_output'],
            user_notes=data.get('user_notes', '')
        )
        
        if success:
            return jsonify({'status': 'success', 'message': 'Feedback submitted successfully'})
        else:
            return jsonify({'error': 'Failed to save feedback'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/feedback/stats', methods=['GET'])
def get_feedback_statistics():
    """Get statistics about the feedback received."""
    try:
        stats = FeedbackSystem.get_feedback_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/retrain', methods=['POST'])
def trigger_retraining():
    """Trigger model retraining with the latest data and feedback."""
    try:
        # In a real implementation, this would be an async task
        success = FeedbackSystem.retrain_models()
        
        if success:
            return jsonify({
                'status': 'success', 
                'message': 'Model retraining has been scheduled.'
            })
        else:
            return jsonify({
                'status': 'error',
                'message': 'Failed to schedule model retraining.'
            }), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    templates_dir = Path(__file__).parent / 'templates'
    templates_dir.mkdir(exist_ok=True)
    
    # Create static directory if it doesn't exist
    static_dir = Path(__file__).parent / 'static'
    static_dir.mkdir(exist_ok=True)
    
    # Run the app
    app.run(debug=True, host='0.0.0.0', port=5000)
