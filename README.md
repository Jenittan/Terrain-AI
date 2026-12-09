# AI-Based Real-Time Landslide Survival Guide

A Python Flask web application for weather-based landslide risk awareness, location-aware meteorological retrieval, machine learning risk estimation, interactive mapping, and practical survival guidance.

## Features

- **Dynamic Location Detection & Lookup:** Supports browser geolocation (with graceful handling of permission denial or unavailable sensors) and manual lookup by city/town name or `latitude, longitude` coordinates via the Open-Meteo Geocoding API.
- **Live Weather & Soil Moisture Integration:** Queries `https://api.open-meteo.com/v1/forecast` dynamically for temperature, relative humidity, atmospheric pressure, wind speed, current precipitation, 24-hour antecedent rainfall accumulation, 24-hour forecast precipitation, and shallow soil moisture (when available).
- **Machine Learning Risk Estimation:** Uses Scikit-learn `RandomForestClassifier` models saved with Joblib (`model/landslide_model.pkl`) alongside a `LogisticRegression` baseline comparison. Missing environmental features (such as unavailable soil moisture or omitted slope angle) are handled by selecting feature-complete model variants rather than substituting arbitrary values.
- **Three-Tier Classification:** Maps predicted probability into `LOW RISK` (< 35%), `MODERATE RISK` (35%-69%), and `HIGH RISK` (>= 70%) with explanations of contributing weather observations and explicit system limitations.
- **Risk-Tier Survival Guidance:** Provides actionable safety steps for each risk tier, household emergency preparedness checklists, and physical slope warning signs.
- **Interactive Map:** Renders the selected coordinates on OpenStreetMap using Leaflet without inventing unverified landslide hazard zones.

## Project Structure

```text
app.py                  # Flask routes, input validation, API endpoints, error handlers
weather.py              # Open-Meteo forecast and geocoding integration
train_model.py          # Synthetic demonstration dataset generator and model training pipeline
predict.py              # Joblib model loader, feature-subset selection, and risk explanation
survival.py             # Risk-tiered survival guidance and emergency preparedness checklists
map_generator.py        # Coordinate validation and Leaflet map configuration
requirements.txt        # Python dependencies
data/
  dataset.csv           # Deterministic synthetic demonstration dataset
model/
  landslide_model.pkl   # Saved Random Forest & baseline model bundle
  model_metrics.json    # Held-out test evaluation metrics and confusion matrices
templates/
  base.html
  index.html
  result.html
  safety_guide.html
  map.html
  about.html
static/
  css/style.css         # Minimal two-color design (#183D32 and #F7F7F2)
  js/script.js          # Geolocation, geocoding lookup, and responsive nav
tests/
  test_app.py           # Automated unit and Flask integration tests
```

## Setup and Installation

### 1. Create a Virtual Environment

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Machine Learning Model

Run `train_model.py` to generate `data/dataset.csv`, train the Random Forest and Logistic Regression baseline models on an 80/20 stratified split, print evaluation metrics, and save `model/landslide_model.pkl`:

```bash
python train_model.py
```

### 4. Run the Flask Application

```bash
python app.py
```

Optional environment variables:
- `FLASK_HOST` (default: `127.0.0.1`)
- `FLASK_PORT` (default: `5000`)
- `FLASK_DEBUG` (default: `false`)
- `FLASK_SECRET_KEY` (optional Flask session secret)
- `WEATHER_API_TIMEOUT` (default: `10` seconds)

### 5. Access in a Browser

Open:

```text
http://127.0.0.1:5000
```

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## Model Limitations & Safety Disclaimer

1. **Synthetic Demonstration Dataset:** `data/dataset.csv` is a deterministic, domain-inspired synthetic demonstration dataset created because no standardized global empirical landslide dataset with synchronized hourly Open-Meteo soil moisture, pressure, and antecedent rainfall is included. This model does **not** provide scientifically validated landslide predictions.
2. **Weather Alone Is Not Sufficient:** Actual landslide initiation depends heavily on terrain slope angle, rock and soil geology, groundwater drainage, vegetation cover, seismic activity, and construction or excavation history.
3. **Grid-Scale Weather Data:** Open-Meteo returns gridded numerical weather model estimates that may differ from localized microclimate rainfall or on-site geotechnical sensors.
4. **Official Alerts Always Take Priority:** Always follow official government meteorological warnings, geological survey advisories, and local emergency services over any estimate shown by this application.
