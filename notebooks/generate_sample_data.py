"""Generate sample datasets for land value and yield prediction models."""

import os
import numpy as np
import pandas as pd
from faker import Faker
from geopy.distance import geodesic

# Initialize Faker for realistic data generation
fake = Faker()

# Set random seed for reproducibility
np.random.seed(42)

# Output directories
DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# Common crop types and their characteristics
CROP_TYPES = {
    'corn': {'base_yield': 150, 'yield_std': 30, 'value_per_ton': 150},
    'wheat': {'base_yield': 60, 'yield_std': 15, 'value_per_ton': 200},
    'soy': {'base_yield': 45, 'yield_std': 10, 'value_per_ton': 350},
    'rice': {'base_yield': 80, 'yield_std': 20, 'value_per_ton': 300},
    'barley': {'base_yield': 50, 'yield_std': 12, 'value_per_ton': 180}
}

# Soil types and their quality scores (1-10)
SOIL_TYPES = {
    'silt_loam': 9,
    'clay_loam': 8,
    'sandy_loam': 7,
    'loam': 9,
    'sandy_clay': 6,
    'silt': 7,
    'sand': 4,
    'clay': 5
}

# Regions with their characteristics (lat, lon, base_value_per_acre, climate_factor)
REGIONS = {
    'Midwest': (41.8781, -93.0977, 8000, 1.1),  # Iowa
    'Great Plains': (39.8333, -99.6000, 5000, 0.9),  # Kansas
    'West Coast': (38.5816, -121.4944, 12000, 1.2),  # California
    'Southeast': (33.7490, -84.3880, 6000, 1.0),  # Georgia
    'Northeast': (42.3601, -71.0589, 15000, 0.8)  # Massachusetts
}

def generate_land_parcels(n=1000):
    """Generate synthetic land parcel data with realistic characteristics."""
    data = []
    
    for _ in range(n):
        # Select a random region
        region = np.random.choice(list(REGIONS.keys()))
        base_lat, base_lon, base_value, climate_factor = REGIONS[region]
        
        # Add some randomness to the location
        lat = base_lat + np.random.normal(0, 0.5)
        lon = base_lon + np.random.normal(0, 0.5)
        
        # Generate realistic land size (acres)
        land_size = max(5, np.random.lognormal(5, 0.5))
        
        # Select a random crop
        crop_type = np.random.choice(list(CROP_TYPES.keys()))
        crop_info = CROP_TYPES[crop_type]
        
        # Generate yield based on crop type and add some noise
        base_yield = crop_info['base_yield']
        yield_std = crop_info['yield_std']
        crop_yield = max(0, np.random.normal(base_yield, yield_std))
        
        # Calculate distance to nearest city (simplified)
        distance_to_city = max(1, np.random.exponential(10))
        
        # Generate soil quality (1-10)
        soil_quality = np.random.choice(list(SOIL_TYPES.values()))
        
        # Calculate land value based on various factors
        value_factor = (
            (crop_yield / base_yield) *  # Relative yield
            (soil_quality / 9) *  # Soil quality impact
            (1 / (1 + 0.1 * distance_to_city)) *  # Distance penalty
            climate_factor *  # Regional climate factor
            (1 + 0.1 * np.random.normal(0, 1))  # Random noise
        )
        
        land_value = base_value * value_factor
        
        data.append({
            'parcel_id': fake.uuid4(),
            'region': region,
            'latitude': lat,
            'longitude': lon,
            'land_size': land_size,
            'crop_type': crop_type,
            'crop_yield': crop_yield,
            'soil_quality': soil_quality,
            'distance_to_city': distance_to_city,
            'land_value': max(1000, land_value)  # Ensure minimum value
        })
    
    return pd.DataFrame(data)

def generate_yield_data(n=2000):
    """Generate synthetic data for yield prediction."""
    data = []
    
    for _ in range(n):
        # Select a random region
        region = np.random.choice(list(REGIONS.keys()))
        base_lat, base_lon, _, _ = REGIONS[region]
        
        # Add some randomness to the location
        lat = base_lat + np.random.normal(0, 0.5)
        lon = base_lon + np.random.normal(0, 0.5)
        
        # Generate realistic land size (acres)
        land_size = max(5, np.random.lognormal(5, 0.5))
        
        # Select a random crop
        crop_type = np.random.choice(list(CROP_TYPES.keys()))
        
        # Select a random soil type
        soil_type = np.random.choice(list(SOIL_TYPES.keys()))
        soil_quality = SOIL_TYPES[soil_type]
        
        # Irrigation (more likely in drier regions)
        irrigation = np.random.random() > 0.6  # 40% chance of irrigation
        
        # Fertilizer usage (low, medium, high)
        fertilizer_usage = np.random.choice(['low', 'medium', 'high'], 
                                          p=[0.2, 0.6, 0.2])
        
        # Generate weather data
        temperature = np.random.normal(15, 5)  # Mean 15°C, std 5°C
        precipitation = np.random.gamma(shape=2, scale=25)  # Skewed towards lower values
        
        # Calculate base yield based on crop type and conditions
        base_yield = CROP_TYPES[crop_type]['base_yield']
        
        # Calculate yield factors
        soil_factor = soil_quality / 9  # 0.44 to 1.0
        irrigation_factor = 1.2 if irrigation else 1.0
        
        # Fertilizer impact
        if fertilizer_usage == 'low':
            fertilizer_factor = 0.8
        elif fertilizer_usage == 'medium':
            fertilizer_factor = 1.0
        else:  # high
            fertilizer_factor = 1.2
        
        # Temperature factor (optimal around 20°C)
        temp_diff = abs(temperature - 20)
        temp_factor = max(0.1, 1 - (temp_diff / 30))
        
        # Precipitation factor (optimal around 50mm/month)
        precip_diff = abs(precipitation - 50)
        precip_factor = max(0.1, 1 - (precip_diff / 100))
        
        # Calculate final yield with some randomness
        yield_value = (
            base_yield *
            soil_factor *
            irrigation_factor *
            fertilizer_factor *
            temp_factor *
            precip_factor *
            (1 + np.random.normal(0, 0.1))  # Random noise
        )
        
        data.append({
            'farm_id': fake.uuid4(),
            'region': region,
            'latitude': lat,
            'longitude': lon,
            'land_size': land_size,
            'crop_type': crop_type,
            'soil_type': soil_type,
            'irrigation': irrigation,
            'fertilizer_usage': fertilizer_usage,
            'temperature': temperature,
            'precipitation': precipitation,
            'yield': max(1, yield_value)  # Ensure positive yield
        })
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Generate and save datasets
    print("Generating land value dataset...")
    land_data = generate_land_parcels(5000)
    land_data.to_csv(os.path.join(DATA_DIR, 'land_parcels.csv'), index=False)
    print(f"Generated {len(land_data)} land parcel records")
    
    print("\nGenerating yield prediction dataset...")
    yield_data = generate_yield_data(10000)
    yield_data.to_csv(os.path.join(DATA_DIR, 'farm_yields.csv'), index=False)
    print(f"Generated {len(yield_data)} farm yield records")
    
    print(f"\nSample data has been saved to {DATA_DIR}/")
