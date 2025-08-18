from __future__ import annotations

import io
import os
import math
import csv
import json
from glob import glob
from datetime import datetime
from typing import List, Optional, Literal, Dict, Any, Tuple
from dataclasses import dataclass

try:
    from fastapi import FastAPI, HTTPException, Query, UploadFile, File, Form
    from fastapi.responses import JSONResponse, StreamingResponse
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field
except ImportError:
    print("FastAPI not installed. Install with: pip install fastapi uvicorn")
    exit(1)

# -----------------------------
# App setup
# -----------------------------
app = FastAPI(
    title="Advanced Agricultural Market Intelligence API",
    description=(
        "PhD-level agricultural economics API with geospatial market intelligence,\n"
        "interactive mapping, price optimization, and farmer-centric analytics.\n\n"
        "Features: Market proximity analysis, price trend forecasting, risk assessment,\n"
        "supply chain optimization, and tokenized farm asset management."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Data loading & caching
# -----------------------------
class DataStore:
    market_data: List[Dict] = None
    source_note: str = ""

DATA = DataStore()

# Canonical schema expected by the app
CANON_COLS = [
    "date", "market", "commodity", "classification", "grade", "sex",
    "wholesale", "retail", "supply_volume", "county"
]

CSV_EXPECTED = [
    "Market", "Commodity", "Classification", "Grade", "Sex",
    "Wholesale", "Retail", "Supply Volume", "County", "Date"
]
def _load_csv_folder(folder: str) -> Optional[List[Dict]]:
    """Load ONLY the preferred CSV 'Market Prices Search.csv' (case-insensitive)."""
    preferred_names = [
        "Market Prices Search.csv",
        "market prices search.csv",
        "Market prices search.csv",
        "MARKET PRICES SEARCH.CSV",
    ]
    for name in preferred_names:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    data = [_standardize_row(row) for row in reader]
                    return data
            except Exception:
                pass 
    # If not found, return None (do not load all CSVs)
    return None

def _standardize_row(row: Dict) -> Dict:
    """Standardize a single row of market data"""
    standardized = {}
    
    for key, value in row.items():
        k = key.strip().lower()
        if k == "date":
            standardized["date"] = value
        elif k == "market":
            standardized["market"] = value
        elif k == "commodity":
            standardized["commodity"] = value
        elif k == "classification":
            standardized["classification"] = value
        elif k == "grade":
            standardized["grade"] = value
        elif k == "sex":
            standardized["sex"] = value
        elif k == "wholesale":
            try:
                standardized["wholesale"] = float(value) if value else 0.0
            except (ValueError, TypeError):
                standardized["wholesale"] = 0.0
        elif k == "retail":
            try:
                standardized["retail"] = float(value) if value else 0.0
            except (ValueError, TypeError):
                standardized["retail"] = 0.0
        elif k in ["supply volume", "supply_volume", "supplyvolume"]:
            try:
                standardized["supply_volume"] = float(value) if value else 0.0
            except (ValueError, TypeError):
                standardized["supply_volume"] = 0.0
        elif k == "county":
            standardized["county"] = value
        elif k in ["produce", "product"]:
            standardized["commodity"] = value
        elif k == "price":
            try:
                standardized["retail"] = float(value) if value else 0.0
            except (ValueError, TypeError):
                standardized["retail"] = 0.0
    
    return standardized


def _load_csv_folder(folder: str) -> Optional[List[Dict]]:
    """Load the preferred CSV 'Market price search.csv' if present; else load all CSVs."""
    # Try preferred filename (case-insensitive)
    preferred_names = [
        "Market price search.csv",
        "market price search.csv",
        "Market Price Search.csv",
        "MARKET PRICE SEARCH.CSV",
    ]
    for name in preferred_names:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            try:
                with open(p, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    data = [_standardize_row(row) for row in reader]
                    return data
            except Exception:
                pass  # fall back to folder glob

    # Fallback: load all CSVs in folder
    paths = sorted(glob(os.path.join(folder, "*.csv")))
    if not paths:
        return None
    all_data = []
    for p in paths:
        try:
            with open(p, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                data = [_standardize_row(row) for row in reader]
                all_data.extend(data)
        except Exception:
            continue
    return all_data if all_data else None


def _load_xlsx(path: str) -> List[Dict]:
    """Load XLSX file - simplified version without pandas"""
    raise HTTPException(status_code=500, detail="XLSX loading not supported in minimal version. Please use CSV files.")


def load_market_data(path: Optional[str] = None, sheet: Optional[str] = None) -> List[Dict]:
    """Load (or reload) market data from CSV folder."""
    folder = os.getenv("MARKET_DATA_DIR", "./market prices")

    # Load CSV data
    csv_data = _load_csv_folder(folder)
    if csv_data is not None and len(csv_data) > 0:
        DATA.market_data = csv_data
        DATA.source_note = f"csv_folder:{os.path.abspath(folder)}"
        return DATA.market_data        
    # If no CSV data found, create sample data for testing
    sample_data = [
        {"market": "Nairobi Market", "commodity": "maize", "retail": 45.0, "wholesale": 40.0, "county": "Nairobi"},
        {"market": "Nakuru Market", "commodity": "beans", "retail": 80.0, "wholesale": 75.0, "county": "Nakuru"},
        {"market": "Mombasa Market", "commodity": "maize", "retail": 50.0, "wholesale": 45.0, "county": "Mombasa"},
    ]
    DATA.market_data = sample_data
    DATA.source_note = "sample_data:fallback"
    return DATA.market_data


# -----------------------------
# Pydantic models
# -----------------------------
class PriceQuery(BaseModel):
    market: Optional[str] = None
    commodity: Optional[str] = None
    county: Optional[str] = None
    classification: Optional[str] = None
    grade: Optional[str] = None
    sex: Optional[str] = None
    date_from: Optional[datetime] = None
    date_to: Optional[datetime] = None
    price_field: Literal["retail", "wholesale"] = "retail"


class TokenOptimizeInput(BaseModel):
    location: Optional[str] = Field(None, description="County or Market to compare against prices")
    crop_type: str = Field(..., description="Commodity name matching your data")
    land_size_ha: float = Field(..., gt=0, description="Land size in hectares")

    # Funding / tokenization controls
    target_raise: Optional[float] = Field(None, gt=0, description="Capital to raise (same currency as prices)")
    tokenize_fraction: float = Field(0.2, gt=0, le=1.0, description="Fraction of project value to tokenize if target_raise not given")

    # Economics & investor assumptions
    required_return: float = Field(0.18, gt=0, description="Investor required annual return (e.g., 0.18 = 18%)")
    payout_ratio: float = Field(0.6, gt=0, le=1.0, description="Share of annual profit paid out as dividends")
    nominal_token_price: float = Field(1.0, gt=0, description="Nominal token price used to size supply")
    price_field: Literal["retail", "wholesale"] = Field("retail", description="Which price column to use")

class FarmROIInput(BaseModel):
    latitude: float = Field(..., description="Farm latitude")
    longitude: float = Field(..., description="Farm longitude")
    harvest_size: float = Field(..., gt=0, description="Harvest size in tonnes")
    crop_type: str = Field(..., description="Type of crop")
    land_size_ha: float = Field(..., gt=0, description="Land size in hectares")
    production_costs: Optional[float] = Field(None, description="Total production costs")

class ICRCTokenConfig(BaseModel):
    token_name: str = Field(..., description="Token name")
    token_symbol: str = Field(..., description="Token symbol")
    total_supply: int = Field(..., description="Total token supply")
    decimals: int = Field(8, description="Token decimals")
    transfer_fee: int = Field(0, description="Transfer fee in smallest units")
    feature_flags: Dict[str, bool] = Field(default_factory=dict, description="ICRC feature flags")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

@dataclass
class MarketLocation:
    name: str
    latitude: float
    longitude: float
    county: str


# -----------------------------
# Utility helpers & Advanced Economics
# -----------------------------

# Kenya county coordinates for market location mapping
KENYA_COUNTIES = {
    "Kwale": (-4.1747, 39.4503),
    "Kirinyaga": (-0.6569, 37.3028),
    "Mombasa": (-4.0435, 39.6682),
    "Nairobi": (-1.2921, 36.8219),
    "Nakuru": (-0.3031, 36.0800),
    "Kiambu": (-1.1748, 36.8356),
    "Machakos": (-1.5177, 37.2634),
    "Murang'a": (-0.7210, 37.1527)
}

class AgriEconomics:
    @staticmethod
    def calculate_volatility(prices: List[float]) -> float:
        """Calculate price volatility using standard deviation of returns"""
        if len(prices) < 2:
            return 0.0
        returns = [math.log(prices[i]/prices[i-1]) for i in range(1, len(prices)) if prices[i-1] > 0]
        if not returns:
            return 0.0
        
        # Calculate standard deviation manually
        mean_return = sum(returns) / len(returns)
        variance = sum((r - mean_return) ** 2 for r in returns) / len(returns)
        std_dev = math.sqrt(variance)
        return float(std_dev * math.sqrt(252))
    
    @staticmethod
    def calculate_sharpe_ratio(returns: List[float], risk_free_rate: float = 0.03) -> float:
        """Calculate risk-adjusted returns"""
        if not returns or len(returns) < 2:
            return 0.0
        excess_returns = [r - risk_free_rate/252 for r in returns]
        
        # Calculate mean and std manually
        mean_excess = sum(excess_returns) / len(excess_returns)
        variance = sum((r - mean_excess) ** 2 for r in excess_returns) / len(excess_returns)
        std_excess = math.sqrt(variance)
        
        return float(mean_excess / std_excess) if std_excess > 0 else 0.0
    
    @staticmethod
    def calculate_var(returns: List[float], confidence: float = 0.05) -> float:
        """Calculate Value at Risk"""
        if not returns:
            return 0.0
        sorted_returns = sorted(returns)
        index = int(confidence * len(sorted_returns))
        return float(sorted_returns[index] if index < len(sorted_returns) else 0.0)

def extract_market_coordinates() -> Dict[str, MarketLocation]:
    """Extract market coordinates from county data"""
    market_locations = {}
    
    if DATA.market_data is not None:
        for row in DATA.market_data:
            market_name = row.get('market', '')
            county = row.get('county', '')
            
            if county in KENYA_COUNTIES and market_name not in market_locations:
                lat, lon = KENYA_COUNTIES[county]
                # Add small random offset for different markets in same county
                import random
                lat += random.uniform(-0.05, 0.05)
                lon += random.uniform(-0.05, 0.05)
                
                market_locations[market_name] = MarketLocation(
                    name=market_name,
                    latitude=lat,
                    longitude=lon,
                    county=county
                )
    
    return market_locations

def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance between two points using Haversine formula"""
    R = 6371  # Earth's radius in kilometers
    
    lat1_rad = math.radians(lat1)
    lon1_rad = math.radians(lon1)
    lat2_rad = math.radians(lat2)
    lon2_rad = math.radians(lon2)
    
    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    
    a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a))
    
    return R * c

def find_nearest_markets(farm_lat: float, farm_lon: float, max_distance_km: float = 100) -> List[Dict]:
    """Find markets within specified distance"""
    market_locations = extract_market_coordinates()
    nearby_markets = []
    
    for market_name, market_loc in market_locations.items():
        try:
            distance = calculate_distance(farm_lat, farm_lon, market_loc.latitude, market_loc.longitude)
            
            if distance <= max_distance_km:
                nearby_markets.append({
                    "name": market_name,
                    "county": market_loc.county,
                    "latitude": market_loc.latitude,
                    "longitude": market_loc.longitude,
                    "distance_km": round(distance, 2)
                })
        except:
            continue
    
    return sorted(nearby_markets, key=lambda x: x["distance_km"])

DEFAULT_YIELD_TONNES_PER_HA = {
    # Example yields; replace with your local agronomic data
    "maize": 3.5,
    "beans": 1.2,
    "wheat": 2.8,
    "potato": 12.0,
    "tomato": 20.0,
}

DEFAULT_COST_PER_HA = {
    "maize": 650.0,
    "beans": 400.0,
    "wheat": 700.0,
    "potato": 1200.0,
    "tomato": 2500.0,
}


def _get_price_values(data: List[Dict], field: str) -> List[float]:
    """Extract price values from market data"""
    if field not in ["retail", "wholesale"]:
        field = "retail"
    
    prices = []
    for row in data:
        if field in row and row[field] is not None:
            try:
                price = float(row[field])
                if price > 0:
                    prices.append(price)
            except (ValueError, TypeError):
                continue
    
    if not prices:
        raise HTTPException(status_code=400, detail=f"No valid {field} prices found")
    
    return prices


def get_avg_price(data: List[Dict], commodity: str, price_field: str = "retail", location: Optional[str] = None) -> float:
    """Get average price for a commodity"""
    filtered_data = []
    
    # Filter by commodity
    for row in data:
        if row.get("commodity", "").lower() == commodity.lower():
            filtered_data.append(row)
    
    # Filter by location if provided
    if location and filtered_data:
        location_filtered = []
        for row in filtered_data:
            county = row.get("county", "").lower()
            market = row.get("market", "").lower()
            if location.lower() in county or location.lower() in market:
                location_filtered.append(row)
        if location_filtered:
            filtered_data = location_filtered
    
    if not filtered_data:
        raise HTTPException(status_code=404, detail=f"No price data found for commodity: {commodity}")
    
    prices = _get_price_values(filtered_data, price_field)
    return sum(prices) / len(prices)


def optimize_tokenomics(
    data: List[Dict],
    *,
    crop_type: str,
    land_size_ha: float,
    location: Optional[str] = None,
    target_raise: Optional[float] = None,
    tokenize_fraction: float = 0.2,
    required_return: float = 0.18,
    payout_ratio: float = 0.6,
    nominal_token_price: float = 1.0,
    price_field: str = "retail",
) -> Dict[str, Any]:
    """
    Simple tokenomics estimator using CSV prices:
    - Revenue = avg_price(location, commodity, price_field) * expected_yield_t/ha * land_size_ha
    - Cost = cost_per_ha * land_size_ha
    - Profit = max(revenue - cost, 0)
    - Project value proxy = profit / required_return (perpetuity-style, simple)
    - If target_raise: supply = ceil(target_raise / nominal_token_price)
      Else: supply = ceil(tokenize_fraction * project_value / nominal_token_price)
    - Also compute dividend-based "fair" price from payout_ratio.
    """
    commodity_key = crop_type.lower()
    yield_per_ha = DEFAULT_YIELD_TONNES_PER_HA.get(commodity_key, 2.0)
    cost_per_ha = DEFAULT_COST_PER_HA.get(commodity_key, 600.0)

    avg_price = get_avg_price(data, crop_type, price_field=price_field, location=location)

    revenue = avg_price * yield_per_ha * land_size_ha
    cost = cost_per_ha * land_size_ha
    profit = max(revenue - cost, 0.0)

    project_value = profit / max(required_return, 1e-6)

    if target_raise is not None:
        supply = max(1, math.ceil(target_raise / nominal_token_price))
        token_price = target_raise / supply
    else:
        amount_to_tokenize = tokenize_fraction * project_value
        supply = max(1, math.ceil(amount_to_tokenize / nominal_token_price))
        token_price = amount_to_tokenize / supply

    dividend_pool = payout_ratio * profit
    dividend_per_token = dividend_pool / supply
    implied_fair_price = dividend_per_token / max(required_return, 1e-6)
    suggested_token_price = (token_price + implied_fair_price) / 2

    return {
        "inputs": {
            "crop_type": crop_type,
            "location": location,
            "land_size_ha": land_size_ha,
            "target_raise": target_raise,
            "tokenize_fraction": tokenize_fraction,
            "required_return": required_return,
            "payout_ratio": payout_ratio,
            "nominal_token_price": nominal_token_price,
            "price_field": price_field,
        },
        "assumptions": {
            "yield_tonnes_per_ha": yield_per_ha,
            "cost_per_ha": cost_per_ha,
            "avg_market_price": avg_price,
            "reference": ["Market data prices", "Our Concept Document"],
            "data_source": DATA.source_note,
        },
        "economics": {
            "revenue": revenue,
            "cost": cost,
            "annual_profit": profit,
            "project_value_proxy": project_value,
        },
        "tokenomics": {
            "supply": supply,
            "raise_driven_token_price": token_price,
            "implied_fair_price_from_dividends": implied_fair_price,
            "suggested_token_price": suggested_token_price,
            "expected_dividend_per_token": dividend_per_token,
        },
    }


# -----------------------------
# Endpoints
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat(), "source": DATA.source_note}


@app.post("/reload")
def reload_data(path: Optional[str] = Form(default=None)):
    data = load_market_data(path=path)
    
    # Get available columns
    columns = set()
    for row in data:
        columns.update(row.keys())
    
    return {
        "rows": len(data),
        "cols": sorted(list(columns)),
        "sample": data[:5] if len(data) >= 5 else data,
        "source": DATA.source_note,
    }


@app.get("/prices")
def list_prices(
    market: Optional[str] = None,
    commodity: Optional[str] = None,
    county: Optional[str] = None,
    classification: Optional[str] = None,
    grade: Optional[str] = None,
    sex: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    price_field: Literal["retail", "wholesale"] = "retail",
):
    data = load_market_data()
    filtered_data = data.copy()

    # Apply filters
    filters = {
        "market": market,
        "commodity": commodity,
        "county": county,
        "classification": classification,
        "grade": grade,
        "sex": sex
    }
    
    for field, value in filters.items():
        if value:
            filtered_data = [
                row for row in filtered_data 
                if value.lower() in row.get(field, "").lower()
            ]

    # Date filtering (simplified - assumes date strings are comparable)
    if date_from:
        filtered_data = [
            row for row in filtered_data 
            if row.get("date", "") >= date_from
        ]
    if date_to:
        filtered_data = [
            row for row in filtered_data 
            if row.get("date", "") <= date_to
        ]

    # Add explicit price column
    for row in filtered_data:
        if price_field in row:
            row["price"] = row[price_field]

    # Get available columns
    columns = set()
    for row in filtered_data:
        columns.update(row.keys())

    return {
        "count": len(filtered_data),
        "columns": sorted(list(columns)),
        "data": filtered_data,
        "price_field": price_field,
    }


@app.get("/graphs/price-trend")
def graph_price_trend(
    commodity: str = Query(..., description="Commodity name"),
    market: Optional[str] = Query(None, description="Market name (optional)"),
    county: Optional[str] = Query(None, description="County (optional)"),
    price_field: Literal["retail", "wholesale"] = "retail",
):
    """Generate price trend analysis without matplotlib dependency"""
    data = load_market_data()
    filtered_data = []
    
    # Filter by commodity
    for row in data:
        if row.get("commodity", "").lower() == commodity.lower():
            filtered_data.append(row)
    
    # Filter by market if provided
    if market and filtered_data:
        market_filtered = []
        for row in filtered_data:
            if market.lower() in row.get("market", "").lower():
                market_filtered.append(row)
        if market_filtered:
            filtered_data = market_filtered
    
    # Filter by county if provided
    if county and filtered_data:
        county_filtered = []
        for row in filtered_data:
            if county.lower() in row.get("county", "").lower():
                county_filtered.append(row)
        if county_filtered:
            filtered_data = county_filtered
    
    if not filtered_data:
        raise HTTPException(status_code=404, detail="No data for the given filter")
    
    # Extract prices
    prices = _get_price_values(filtered_data, price_field)
    
    # Generate simple text-based trend analysis
    avg_price = sum(prices) / len(prices)
    min_price = min(prices)
    max_price = max(prices)
    
    trend_data = {
        "commodity": commodity,
        "price_field": price_field,
        "market_filter": market,
        "county_filter": county,
        "data_points": len(prices),
        "average_price": round(avg_price, 2),
        "min_price": round(min_price, 2),
        "max_price": round(max_price, 2),
        "price_range": round(max_price - min_price, 2),
        "volatility": round((max_price - min_price) / avg_price * 100, 2) if avg_price > 0 else 0,
        "note": "Graphical visualization requires matplotlib installation"
    }
    
    return JSONResponse(content=trend_data)


@app.get("/graphs/grouped")
def graph_grouped(
    group_by: Literal["market", "commodity", "county", "classification", "grade", "sex"] = Query(...),
    commodity: Optional[str] = None,
    market: Optional[str] = None,
    county: Optional[str] = None,
    classification: Optional[str] = None,
    grade: Optional[str] = None,
    sex: Optional[str] = None,
    price_field: Literal["retail", "wholesale"] = "retail",
):
    """Generate grouped price analysis without matplotlib dependency"""
    data = load_market_data()
    filtered_data = data.copy()

    # Apply filters
    filters = {
        "commodity": commodity,
        "market": market,
        "county": county,
        "classification": classification,
        "grade": grade,
        "sex": sex
    }
    
    for field, value in filters.items():
        if value:
            filtered_data = [
                row for row in filtered_data 
                if value.lower() in row.get(field, "").lower()
            ]

    if not filtered_data:
        raise HTTPException(status_code=404, detail="No data for the given filters")

    # Group and calculate averages
    groups = {}
    for row in filtered_data:
        group_value = row.get(group_by, "Unknown")
        if group_value not in groups:
            groups[group_value] = []
        
        if price_field in row and row[price_field] is not None:
            try:
                price = float(row[price_field])
                if price > 0:
                    groups[group_value].append(price)
            except (ValueError, TypeError):
                continue
    
    # Calculate averages and sort
    group_averages = []
    for group_name, prices in groups.items():
        if prices:
            avg_price = sum(prices) / len(prices)
            group_averages.append({
                "group": group_name,
                "average_price": round(avg_price, 2),
                "data_points": len(prices)
            })
    
    # Sort by average price descending
    group_averages.sort(key=lambda x: x["average_price"], reverse=True)
    
    return {
        "group_by": group_by,
        "price_field": price_field,
        "filters_applied": {k: v for k, v in filters.items() if v},
        "groups_found": len(group_averages),
        "grouped_data": group_averages,
        "note": "Graphical visualization requires matplotlib installation"
    }


@app.post("/token/optimize")
def token_optimize(payload: TokenOptimizeInput):
    data = load_market_data()
    result = optimize_tokenomics(
        data,
        crop_type=payload.crop_type,
        land_size_ha=payload.land_size_ha,
        location=payload.location,
        target_raise=payload.target_raise,
        tokenize_fraction=payload.tokenize_fraction,
        required_return=payload.required_return,
        payout_ratio=payload.payout_ratio,
        nominal_token_price=payload.nominal_token_price,
        price_field=payload.price_field,
    )
    return result


# -----------------------------
# Advanced ROI & Market Analysis Endpoints
# -----------------------------

def analyze_price_trends_advanced(crop_type: str, market_name: Optional[str] = None) -> Dict:
    """Analyze price trends with volatility analysis"""
    data = load_market_data()
    filtered_data = []
    
    # Filter by commodity
    for row in data:
        if crop_type.lower() in row.get('commodity', '').lower():
            filtered_data.append(row)
    
    # Filter by market if specified
    if market_name:
        market_filtered = []
        for row in filtered_data:
            if row.get('market', '') == market_name:
                market_filtered.append(row)
        filtered_data = market_filtered
    
    if not filtered_data:
        return {"error": "No price data found"}
    
    # Extract prices
    retail_prices = []
    wholesale_prices = []
    
    for row in filtered_data:
        if 'retail' in row and row['retail'] is not None:
            try:
                price = float(row['retail'])
                if price > 0:
                    retail_prices.append(price)
            except (ValueError, TypeError):
                pass
        
        if 'wholesale' in row and row['wholesale'] is not None:
            try:
                price = float(row['wholesale'])
                if price > 0:
                    wholesale_prices.append(price)
            except (ValueError, TypeError):
                pass
    
    economics = AgriEconomics()
    
    # Calculate statistics manually
    def calculate_stats(prices):
        if not prices:
            return {"avg": 0, "std": 0}
        avg = sum(prices) / len(prices)
        variance = sum((p - avg) ** 2 for p in prices) / len(prices)
        std = math.sqrt(variance)
        return {"avg": avg, "std": std}
    
    retail_stats = calculate_stats(retail_prices)
    wholesale_stats = calculate_stats(wholesale_prices)
    
    # Simple trend calculation (slope of linear regression)
    def calculate_trend(prices):
        if len(prices) < 2:
            return 0
        n = len(prices)
        x_vals = list(range(n))
        x_mean = sum(x_vals) / n
        y_mean = sum(prices) / n
        
        numerator = sum((x_vals[i] - x_mean) * (prices[i] - y_mean) for i in range(n))
        denominator = sum((x_vals[i] - x_mean) ** 2 for i in range(n))
        
        return numerator / denominator if denominator != 0 else 0
    
    return {
        "price_statistics": {
            "retail_avg": round(retail_stats["avg"], 2),
            "retail_std": round(retail_stats["std"], 2),
            "wholesale_avg": round(wholesale_stats["avg"], 2),
            "wholesale_std": round(wholesale_stats["std"], 2),
        },
        "volatility_analysis": {
            "retail_volatility": economics.calculate_volatility(retail_prices),
            "wholesale_volatility": economics.calculate_volatility(wholesale_prices),
        },
        "trend_analysis": {
            "retail_trend": round(calculate_trend(retail_prices), 4),
            "wholesale_trend": round(calculate_trend(wholesale_prices), 4),
        }
    }

def calculate_farm_roi(farm_input: FarmROIInput) -> Dict:
    """Calculate comprehensive ROI for farmer"""
    # Find nearest markets
    nearest_markets = find_nearest_markets(farm_input.latitude, farm_input.longitude)
    
    if not nearest_markets:
        raise HTTPException(status_code=404, detail="No nearby markets found")
    
    # Get price analysis
    price_analysis = analyze_price_trends_advanced(farm_input.crop_type)
    
    if "error" in price_analysis:
        raise HTTPException(status_code=404, detail=price_analysis["error"])
    
    # Calculate revenue scenarios
    retail_price = price_analysis["price_statistics"]["retail_avg"]
    wholesale_price = price_analysis["price_statistics"]["wholesale_avg"]
    
    retail_revenue = farm_input.harvest_size * retail_price
    wholesale_revenue = farm_input.harvest_size * wholesale_price
    
    # Estimate costs if not provided
    if farm_input.production_costs is None:
        cost_per_ha = DEFAULT_COST_PER_HA.get(farm_input.crop_type.lower(), 800)
        estimated_cost = cost_per_ha * farm_input.land_size_ha
    else:
        estimated_cost = farm_input.production_costs
    
    # Calculate ROI scenarios
    retail_profit = retail_revenue - estimated_cost
    wholesale_profit = wholesale_revenue - estimated_cost
    
    retail_roi = (retail_profit / estimated_cost) * 100 if estimated_cost > 0 else 0
    wholesale_roi = (wholesale_profit / estimated_cost) * 100 if estimated_cost > 0 else 0
    
    return {
        "farm_location": {"latitude": farm_input.latitude, "longitude": farm_input.longitude},
        "crop_analysis": {
            "crop_type": farm_input.crop_type,
            "harvest_size_tonnes": farm_input.harvest_size,
            "land_size_ha": farm_input.land_size_ha
        },
        "market_access": {
            "nearest_markets_count": len(nearest_markets),
            "closest_market": nearest_markets[0] if nearest_markets else None,
            "markets_within_50km": len([m for m in nearest_markets if m["distance_km"] <= 50])
        },
        "revenue_scenarios": {
            "retail_revenue": retail_revenue,
            "wholesale_revenue": wholesale_revenue,
            "estimated_costs": estimated_cost
        },
        "profit_scenarios": {
            "retail_profit": retail_profit,
            "wholesale_profit": wholesale_profit
        },
        "roi_scenarios": {
            "retail_roi_percent": retail_roi,
            "wholesale_roi_percent": wholesale_roi,
            "break_even_price": estimated_cost / farm_input.harvest_size if farm_input.harvest_size > 0 else 0
        },
        "risk_metrics": {
            "price_volatility": price_analysis["volatility_analysis"]["retail_volatility"],
            "market_trend": price_analysis["trend_analysis"]["retail_trend"],
            "market_access_risk": "Low" if len(nearest_markets) >= 3 else "High"
        },
        "recommendations": generate_roi_recommendations(retail_roi, wholesale_roi, price_analysis, len(nearest_markets))
    }

def generate_roi_recommendations(retail_roi: float, wholesale_roi: float, price_analysis: Dict, market_count: int) -> List[str]:
    """Generate actionable recommendations based on ROI analysis"""
    recommendations = []
    
    if retail_roi > 25:
        recommendations.append("Excellent ROI potential - focus on direct retail sales")
    elif retail_roi > 15:
        recommendations.append("Good ROI - consider mixed retail/wholesale strategy")
    elif retail_roi < 10:
        recommendations.append("Low ROI - review cost structure and consider crop diversification")
    
    if price_analysis["volatility_analysis"]["retail_volatility"] > 0.3:
        recommendations.append("High price volatility detected - consider forward contracts or hedging")
    
    if market_count < 3:
        recommendations.append("Limited market access - explore transportation cooperatives")
    
    if price_analysis["trend_analysis"]["retail_trend"] < 0:
        recommendations.append("Declining price trend - monitor market conditions closely")
    
    return recommendations

def optimize_icrc_token_advanced(farm_data: Dict, tokenomics_params: Dict) -> ICRCTokenConfig:
    """Generate optimal ICRC token configuration for farm tokenization"""
    
    # Calculate token economics
    farm_value = farm_data["roi_scenarios"]["retail_revenue"] * 5  # 5-year projection
    tokenization_percentage = tokenomics_params.get("tokenization_percentage", 0.3)
    token_value = farm_value * tokenization_percentage
    
    # Optimal supply calculation using economic principles
    target_token_price = tokenomics_params.get("target_price", 10.0)
    optimal_supply = int(token_value / target_token_price) if target_token_price > 0 else 1
    
    # Transfer fee optimization (0.1% for liquidity)
    transfer_fee = max(1, int(optimal_supply * 0.001))
    
    # Generate token configuration
    return ICRCTokenConfig(
        token_name=f"{farm_data['crop_analysis']['crop_type'].title()} Farm Token",
        token_symbol=f"{farm_data['crop_analysis']['crop_type'][:3].upper()}FT",
        total_supply=optimal_supply,
        decimals=8,
        transfer_fee=transfer_fee,
        feature_flags={
            "icrc2_approve": True,
            "icrc2_transfer_from": True,
            "icrc3_archive": True,
            "icrc1_metadata": True
        },
        metadata={
            "farm_location": farm_data["farm_location"],
            "crop_type": farm_data["crop_analysis"]["crop_type"],
            "land_size_ha": farm_data["crop_analysis"]["land_size_ha"],
            "projected_annual_yield": farm_data["crop_analysis"]["harvest_size_tonnes"],
            "roi_retail_percent": farm_data["roi_scenarios"]["retail_roi_percent"],
            "risk_level": farm_data["risk_metrics"]["market_access_risk"],
            "tokenization_ratio": tokenization_percentage,
            "backing_asset_value": farm_value,
            "creation_date": datetime.utcnow().isoformat()
        }
    )

@app.post("/farm/roi-analysis")
def analyze_farm_roi(farm_input: FarmROIInput):
    """Comprehensive ROI analysis for a farm with market intelligence"""
    try:
        roi_data = calculate_farm_roi(farm_input)
        return roi_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/markets/nearest")
def get_nearest_markets(
    latitude: float = Query(..., description="Farm latitude"),
    longitude: float = Query(..., description="Farm longitude"),
    max_distance: float = Query(100, description="Maximum distance in km")
):
    """Find markets closest to farm location"""
    markets = find_nearest_markets(latitude, longitude, max_distance)
    return {
        "farm_location": {"latitude": latitude, "longitude": longitude},
        "markets_found": len(markets),
        "markets": markets
    }

@app.get("/markets/best-prices")
def get_best_price_markets(
    crop_type: str = Query(..., description="Crop type to analyze"),
    price_type: str = Query("retail", description="Price type: retail or wholesale")
):
    """Find markets with best prices for specific crop"""
    data = load_market_data()
    filtered_data = []
    
    # Filter by commodity
    for row in data:
        if crop_type.lower() in row.get('commodity', '').lower():
            filtered_data.append(row)
    
    if not filtered_data:
        raise HTTPException(status_code=404, detail="No price data found for this crop")
    
    market_locations = extract_market_coordinates()
    
    # Group prices by market
    market_groups = {}
    price_col = 'retail' if price_type.lower() == 'retail' else 'wholesale'
    
    for row in filtered_data:
        market = row.get('market', '')
        if market and price_col in row and row[price_col] is not None:
            try:
                price = float(row[price_col])
                if price > 0:
                    if market not in market_groups:
                        market_groups[market] = []
                    market_groups[market].append(price)
            except (ValueError, TypeError):
                continue
    
    # Calculate market statistics
    market_prices = []
    for market, prices in market_groups.items():
        if market in market_locations and prices:
            loc = market_locations[market]
            avg_price = sum(prices) / len(prices)
            
            # Calculate standard deviation
            variance = sum((p - avg_price) ** 2 for p in prices) / len(prices)
            std_dev = math.sqrt(variance)
            
            market_prices.append({
                "market": market,
                "county": loc.county,
                "average_price": round(avg_price, 2),
                "price_stability": round(1 / (std_dev + 1), 3) if std_dev > 0 else 1.0,
                "data_points": len(prices),
                "latitude": loc.latitude,
                "longitude": loc.longitude
            })
    
    return {
        "crop_type": crop_type,
        "price_type": price_type,
        "markets_analyzed": len(market_prices),
        "top_markets_by_price": sorted(market_prices, key=lambda x: x["average_price"], reverse=True)
    }

def find_nearest_markets_with_prices(farm_lat: float, farm_lng: float, crop_type: str, radius_km: float, max_markets: int) -> List[Dict]:
    """Find nearest markets with price data for specific crop"""
    data = load_market_data()
    filtered_data = []
    
    # Filter by commodity
    for row in data:
        if crop_type.lower() in row.get('commodity', '').lower():
            filtered_data.append(row)
    
    if not filtered_data:
        return []
    
    market_locations = extract_market_coordinates()
    markets_with_prices = []
    
    # Group prices by market
    market_groups = {}
    for row in filtered_data:
        market = row.get('market', '')
        if market and 'retail' in row and row['retail'] is not None:
            try:
                price = float(row['retail'])
                if price > 0:
                    if market not in market_groups:
                        market_groups[market] = []
                    market_groups[market].append(price)
            except (ValueError, TypeError):
                continue
    
    # Calculate distances and filter by radius
    for market, prices in market_groups.items():
        if market in market_locations and prices:
            market_loc = market_locations[market]
            
            try:
                distance = calculate_distance(farm_lat, farm_lng, market_loc.latitude, market_loc.longitude)
                
                if distance <= radius_km:
                    avg_price = sum(prices) / len(prices)
                    markets_with_prices.append({
                        "market": market,
                        "county": market_loc.county,
                        "latitude": market_loc.latitude,
                        "longitude": market_loc.longitude,
                        "distance_km": round(distance, 2),
                        "avg_price": round(avg_price, 2)
                    })
            except:
                continue
    
    # Sort by distance and limit results
    sorted_markets = sorted(markets_with_prices, key=lambda x: x["distance_km"])[:max_markets]
    return sorted_markets

def generate_interactive_market_map(farmer_lat: float, farmer_lng: float, market_markers: List[Dict]) -> str:
    """Generate interactive HTML map with farmer location and nearby markets"""
    
    # Create a simple HTML map using Leaflet.js
    map_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Farm Market Intelligence Map</title>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css" />
        <style>
            #map {{ height: 500px; width: 100%; }}
            .price-high {{ background-color: #28a745; }}
            .price-medium {{ background-color: #ffc107; }}
            .price-low {{ background-color: #dc3545; }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
        <script>
            var map = L.map('map').setView([{farmer_lat}, {farmer_lng}], 10);
            
            L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
                attribution: '© OpenStreetMap contributors'
            }}).addTo(map);
            
            // Farmer location
            var farmerIcon = L.divIcon({{
                className: 'farmer-marker',
                html: '<div style="background-color: blue; width: 20px; height: 20px; border-radius: 50%; border: 2px solid white;"></div>',
                iconSize: [20, 20]
            }});
            
            L.marker([{farmer_lat}, {farmer_lng}], {{icon: farmerIcon}})
                .addTo(map)
                .bindPopup('<b>Your Farm Location</b>');
            
            // Market markers
    """
    
    for marker in market_markers:
        color = "green" if marker["price_tier"] == "high" else "orange" if marker["price_tier"] == "medium" else "red"
        map_html += f"""
            var marketIcon{marker['lat']} = L.divIcon({{
                className: 'market-marker',
                html: '<div style="background-color: {color}; width: 15px; height: 15px; border-radius: 50%; border: 2px solid white;"></div>',
                iconSize: [15, 15]
            }});
            
            L.marker([{marker['lat']}, {marker['lng']}], {{icon: marketIcon{marker['lat']}}})
                .addTo(map)
                .bindPopup('<b>{marker['title']}</b><br>{marker['info']}');
        """
    
    map_html += """
        </script>
    </body>
    </html>
    """
    
    return map_html

def generate_market_insights(markets: List[Dict]) -> Dict:
    """Generate actionable market insights for farmers"""
    if not markets:
        return {"message": "No markets found in the specified area"}
    
    avg_distance = sum(m["distance_km"] for m in markets) / len(markets)
    avg_price = sum(m["avg_price"] for m in markets) / len(markets)
    
    best_market = max(markets, key=lambda x: x["avg_price"])
    closest_market = min(markets, key=lambda x: x["distance_km"])
    
    insights = {
        "market_summary": {
            "total_markets": len(markets),
            "average_distance_km": round(avg_distance, 2),
            "average_price": round(avg_price, 2)
        },
        "recommendations": {
            "best_price_market": {
                "name": best_market["market"],
                "price": best_market["avg_price"],
                "distance_km": best_market["distance_km"],
                "county": best_market["county"]
            },
            "closest_market": {
                "name": closest_market["market"],
                "price": closest_market["avg_price"],
                "distance_km": closest_market["distance_km"],
                "county": closest_market["county"]
            }
        },
        "strategy_advice": []
    }
    
    # Generate strategic advice
    if best_market["distance_km"] <= 25:
        insights["strategy_advice"].append("Best price market is within reasonable transport distance")
    else:
        insights["strategy_advice"].append("Consider transport costs vs price premium for best market")
    
    if len(markets) >= 5:
        insights["strategy_advice"].append("Good market access - leverage competition for better prices")
    else:
        insights["strategy_advice"].append("Limited market options - consider cooperative selling")
    
    price_variance = max(m["avg_price"] for m in markets) - min(m["avg_price"] for m in markets)
    if price_variance > avg_price * 0.2:
        insights["strategy_advice"].append("Significant price differences detected - shop around for best deals")
    
    return insights

@app.get("/maps/farmer-market-dashboard")
def get_farmer_dashboard(
    farmer_lat: float = Query(..., description="Farmer's latitude"),
    farmer_lng: float = Query(..., description="Farmer's longitude"),
    crop_type: str = Query(..., description="Crop type for analysis"),
    radius_km: float = Query(50, description="Search radius in kilometers")
):
    """Complete farmer market intelligence dashboard"""
    
    # Get comprehensive market data
    nearest_markets = find_nearest_markets_with_prices(farmer_lat, farmer_lng, crop_type, radius_km, 15)
    
    if not nearest_markets:
        raise HTTPException(status_code=404, detail="No markets found for this crop in the specified area")
    
    # Generate price analysis
    price_analysis = analyze_price_trends_advanced(crop_type)
    
    # Create market insights
    insights = generate_market_insights(nearest_markets)
    
    # Generate map markers
    market_markers = []
    for market in nearest_markets:
        price_tier = "high" if market["avg_price"] > 50 else "medium" if market["avg_price"] > 30 else "low"
        market_markers.append({
            "lat": market["latitude"],
            "lng": market["longitude"],
            "title": market["market"],
            "info": f"Distance: {market['distance_km']}km | Price: ${market['avg_price']}",
            "price_tier": price_tier
        })
    
    # Generate interactive map
    interactive_map = generate_interactive_market_map(farmer_lat, farmer_lng, market_markers)
    
    return {
        "farmer_location": {"latitude": farmer_lat, "longitude": farmer_lng},
        "crop_analysis": {
            "crop_type": crop_type,
            "search_radius_km": radius_km,
            "markets_found": len(nearest_markets)
        },
        "market_data": nearest_markets,
        "price_intelligence": price_analysis,
        "market_insights": insights,
        "interactive_map_html": interactive_map,
        "api_endpoints": {
            "roi_analysis": "/farm/roi-analysis",
            "nearest_markets": "/markets/nearest",
            "best_prices": "/markets/best-prices",
            "price_trends": "/graphs/price-trend"
        }
    }

# Advanced PhD-level Agricultural Economics Features

@app.get("/economics/supply-chain-optimization")
def optimize_supply_chain(
    farmer_lat: float = Query(..., description="Farm latitude"),
    farmer_lng: float = Query(..., description="Farm longitude"),
    crop_type: str = Query(..., description="Crop type"),
    harvest_volume: float = Query(..., description="Expected harvest volume in tonnes")
):
    """Advanced supply chain optimization using economic theory"""
    
    markets = find_nearest_markets_with_prices(farmer_lat, farmer_lng, crop_type, 100, 20)
    
    if not markets:
        raise HTTPException(status_code=404, detail="No markets found")
    
    # Calculate transport costs (simplified model: $0.5 per km per tonne)
    transport_cost_per_km_tonne = 0.5
    
    optimized_routes = []
    for market in markets:
        transport_cost = market["distance_km"] * transport_cost_per_km_tonne * harvest_volume
        net_revenue = (market["avg_price"] * harvest_volume) - transport_cost
        profit_margin = (net_revenue / (market["avg_price"] * harvest_volume)) * 100 if market["avg_price"] > 0 else 0
        
        optimized_routes.append({
            "market": market["market"],
            "county": market["county"],
            "distance_km": market["distance_km"],
            "price_per_tonne": market["avg_price"],
            "transport_cost": round(transport_cost, 2),
            "gross_revenue": round(market["avg_price"] * harvest_volume, 2),
            "net_revenue": round(net_revenue, 2),
            "profit_margin_percent": round(profit_margin, 2)
        })
    
    # Sort by net revenue (optimal route)
    optimized_routes.sort(key=lambda x: x["net_revenue"], reverse=True)
    
    return {
        "farm_location": {"latitude": farmer_lat, "longitude": farmer_lng},
        "harvest_volume_tonnes": harvest_volume,
        "crop_type": crop_type,
        "optimal_market": optimized_routes[0] if optimized_routes else None,
        "all_routes_ranked": optimized_routes,
        "economic_insights": {
            "best_net_revenue": optimized_routes[0]["net_revenue"] if optimized_routes else 0,
            "transport_efficiency": "High" if optimized_routes and optimized_routes[0]["profit_margin_percent"] > 80 else "Medium",
            "market_concentration": len([r for r in optimized_routes if r["net_revenue"] > 0])
        }
    }

@app.get("/economics/risk-assessment")
def assess_agricultural_risk(
    crop_type: str = Query(..., description="Crop type for risk analysis"),
    farm_size_ha: float = Query(..., description="Farm size in hectares"),
    location: Optional[str] = Query(None, description="County or region")
):
    """Comprehensive agricultural risk assessment using economic models"""
    
    # Price volatility analysis
    price_analysis = analyze_price_trends_advanced(crop_type, location)
    
    if "error" in price_analysis:
        raise HTTPException(status_code=404, detail="Insufficient data for risk analysis")
    
    # Calculate various risk metrics
    retail_volatility = price_analysis["volatility_analysis"]["retail_volatility"]
    price_trend = price_analysis["trend_analysis"]["retail_trend"]
    
    # Risk scoring (0-100, higher = more risky)
    volatility_risk = min(retail_volatility * 100, 100)
    trend_risk = max(-price_trend * 10, 0) if price_trend < 0 else 0
    size_risk = max(50 - farm_size_ha * 2, 0)  # Smaller farms = higher risk
    
    total_risk_score = (volatility_risk + trend_risk + size_risk) / 3
    
    # Risk categorization
    if total_risk_score < 30:
        risk_category = "Low Risk"
        risk_color = "green"
    elif total_risk_score < 60:
        risk_category = "Medium Risk"
        risk_color = "yellow"
    else:
        risk_category = "High Risk"
        risk_color = "red"
    
    # Generate risk mitigation strategies
    mitigation_strategies = []
    
    if volatility_risk > 40:
        mitigation_strategies.append("Consider forward contracts to hedge price volatility")
        mitigation_strategies.append("Diversify crop portfolio to reduce single-crop risk")
    
    if trend_risk > 20:
        mitigation_strategies.append("Monitor market trends closely - consider alternative crops")
    
    if size_risk > 30:
        mitigation_strategies.append("Consider cooperative farming to achieve economies of scale")
    
    if total_risk_score > 50:
        mitigation_strategies.append("Explore crop insurance options")
        mitigation_strategies.append("Build emergency fund for 3-6 months operating expenses")
    
    return {
        "crop_type": crop_type,
        "farm_size_ha": farm_size_ha,
        "location": location,
        "risk_assessment": {
            "overall_risk_score": round(total_risk_score, 2),
            "risk_category": risk_category,
            "risk_color": risk_color
        },
        "risk_components": {
            "price_volatility_risk": round(volatility_risk, 2),
            "market_trend_risk": round(trend_risk, 2),
            "farm_size_risk": round(size_risk, 2)
        },
        "market_metrics": {
            "price_volatility_annual": round(retail_volatility, 4),
            "price_trend_slope": round(price_trend, 4),
            "avg_retail_price": price_analysis["price_statistics"]["retail_avg"]
        },
        "mitigation_strategies": mitigation_strategies,
        "recommended_actions": {
            "immediate": mitigation_strategies[:2] if len(mitigation_strategies) >= 2 else mitigation_strategies,
            "long_term": mitigation_strategies[2:] if len(mitigation_strategies) > 2 else []
        }
    }

# Call load_market_data on startup
load_market_data()