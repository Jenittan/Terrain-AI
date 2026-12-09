"""Prediction module for the AI-Based Real-Time Landslide Survival Guide.

Loads the Joblib-persisted Random Forest bundle trained by train_model.py,
selects the feature-complete model matching available observations without
silently inventing missing values, classifies risk into LOW / MODERATE / HIGH
using documented probability thresholds, and explains contributing factors and
scientific limitations.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from train_model import (
    ALL_FEATURES,
    FULL_NO_SOIL_FEATURES,
    MINIMAL_WEATHER_FEATURES,
    MODEL_PATH,
    WEATHER_FEATURES,
    WEATHER_NO_SOIL_FEATURES,
)

_CACHED_BUNDLE: dict[str, Any] | None = None


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained Joblib model artifact is missing."""


def load_model_bundle(
    model_path: Path = MODEL_PATH,
    force_reload: bool = False,
) -> dict[str, Any]:
    """Load the saved Joblib model bundle from disk."""
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is not None and not force_reload and model_path == MODEL_PATH:
        return _CACHED_BUNDLE

    if not model_path.exists():
        raise ModelNotFoundError(
            f"Trained model file not found at '{model_path}'. Run 'python train_model.py' first."
        )

    bundle = joblib.load(model_path)
    if model_path == MODEL_PATH:
        _CACHED_BUNDLE = bundle
    return bundle


def get_model_metadata(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Return stored training metrics, feature importances, and dataset metadata."""
    bundle = load_model_bundle(model_path=model_path)
    return bundle.get("metadata", {})


def _is_valid_number(value: Any) -> bool:
    """Return True if value is a finite real number (excluding booleans)."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _select_model_key(observed: dict[str, float | None]) -> str | None:
    """Select the richest pre-trained Random Forest subset with zero missing values."""
    candidates: list[tuple[str, list[str]]] = [
        ("full_8", ALL_FEATURES),
        ("weather_7", WEATHER_FEATURES),
        ("full_no_soil_7", FULL_NO_SOIL_FEATURES),
        ("weather_no_soil_6", WEATHER_NO_SOIL_FEATURES),
        ("minimal_weather_3", MINIMAL_WEATHER_FEATURES),
    ]
    for key, required_cols in candidates:
        if all(_is_valid_number(observed.get(col)) for col in required_cols):
            return key
    return None


def classify_probability(probability: float, thresholds: dict[str, float]) -> str:
    """Classify predicted susceptibility probability into LOW, MODERATE, or HIGH."""
    low_max = float(thresholds.get("low_max", 0.35))
    moderate_max = float(thresholds.get("moderate_max", 0.70))
    if probability < low_max:
        return "LOW"
    if probability < moderate_max:
        return "MODERATE"
    return "HIGH"


def _describe_contributing_factors(observed: dict[str, float | None]) -> list[str]:
    """Produce transparent, observation-grounded notes on weather/terrain inputs."""
    factors: list[str] = []

    rain_24h = observed.get("rainfall_24h_mm")
    if rain_24h is not None:
        if rain_24h >= 75.0:
            factors.append(
                f"High 24-hour rainfall accumulation ({rain_24h:.1f} mm) significantly increases soil saturation potential."
            )
        elif rain_24h >= 25.0:
            factors.append(
                f"Moderate 24-hour rainfall accumulation ({rain_24h:.1f} mm) contributes to damp ground conditions."
            )
        else:
            factors.append(
                f"Low 24-hour rainfall accumulation ({rain_24h:.1f} mm) indicates limited recent water loading."
            )

    rain_now = observed.get("rainfall_mm")
    if rain_now is not None:
        if rain_now >= 10.0:
            factors.append(
                f"Heavy current precipitation ({rain_now:.2f} mm) adds rapid surface runoff stress."
            )
        elif rain_now > 0.5:
            factors.append(
                f"Active light-to-moderate precipitation ({rain_now:.2f} mm) is currently occurring."
            )
        else:
            factors.append(
                f"Minimal or no current precipitation ({rain_now:.2f} mm) observed at this hour."
            )

    soil = observed.get("soil_moisture")
    if soil is not None:
        if soil >= 0.40:
            factors.append(
                f"Elevated shallow soil moisture ({soil:.3f} m3/m3) indicates near-saturated surface soil."
            )
        elif soil >= 0.28:
            factors.append(
                f"Moderate shallow soil moisture ({soil:.3f} m3/m3) indicates damp upper soil layers."
            )
        else:
            factors.append(
                f"Relatively low shallow soil moisture ({soil:.3f} m3/m3) suggests unsaturated surface soil."
            )

    humidity = observed.get("humidity_pct")
    if humidity is not None:
        if humidity >= 85.0:
            factors.append(
                f"High relative humidity ({humidity:.0f}%) reduces surface evaporation."
            )
        else:
            factors.append(
                f"Relative humidity is {humidity:.0f}%."
            )

    pressure = observed.get("pressure_hpa")
    if pressure is not None and pressure <= 1002.0:
        factors.append(
            f"Low atmospheric pressure ({pressure:.1f} hPa) is consistent with unsettled storm weather."
        )

    wind = observed.get("wind_speed_kmh")
    if wind is not None and wind >= 40.0:
        factors.append(
            f"Strong winds ({wind:.1f} km/h) can increase mechanical stress on slope vegetation."
        )

    slope = observed.get("slope_angle_deg")
    if slope is not None:
        if slope >= 25.0:
            factors.append(
                f"User-supplied steep slope angle ({slope:.1f} deg) elevates gravitational instability risk."
            )
        elif slope >= 12.0:
            factors.append(
                f"User-supplied moderate slope angle ({slope:.1f} deg) was included in the estimate."
            )
        else:
            factors.append(
                f"User-supplied gentle slope angle ({slope:.1f} deg) reduces slope-driven susceptibility."
            )

    return factors


def predict_landslide_risk(
    weather_data: dict[str, Any],
    slope_angle_deg: float | None = None,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Estimate landslide risk from weather observations and optional slope angle."""
    bundle = load_model_bundle(model_path=model_path)
    thresholds = bundle.get("thresholds", {"low_max": 0.35, "moderate_max": 0.70})

    feature_labels = {
        "rainfall_mm": "Current precipitation",
        "rainfall_24h_mm": "24-hour rainfall accumulation",
        "soil_moisture": "Soil moisture",
        "humidity_pct": "Relative humidity",
        "temperature_c": "Temperature",
        "pressure_hpa": "Atmospheric pressure",
        "wind_speed_kmh": "Wind speed",
        "slope_angle_deg": "Terrain slope angle",
    }

    observed: dict[str, float | None] = {
        "rainfall_mm": float(weather_data["rainfall_mm"])
        if _is_valid_number(weather_data.get("rainfall_mm"))
        else None,
        "rainfall_24h_mm": float(weather_data["rainfall_24h_mm"])
        if _is_valid_number(weather_data.get("rainfall_24h_mm"))
        else None,
        "soil_moisture": float(weather_data["soil_moisture"])
        if _is_valid_number(weather_data.get("soil_moisture"))
        else None,
        "humidity_pct": float(weather_data["humidity_pct"])
        if _is_valid_number(weather_data.get("humidity_pct"))
        else None,
        "temperature_c": float(weather_data["temperature_c"])
        if _is_valid_number(weather_data.get("temperature_c"))
        else None,
        "pressure_hpa": float(weather_data["pressure_hpa"])
        if _is_valid_number(weather_data.get("pressure_hpa"))
        else None,
        "wind_speed_kmh": float(weather_data["wind_speed_kmh"])
        if _is_valid_number(weather_data.get("wind_speed_kmh"))
        else None,
        "slope_angle_deg": float(slope_angle_deg)
        if _is_valid_number(slope_angle_deg)
        else None,
    }

    missing_features = [
        feature_labels[col]
        for col in ALL_FEATURES
        if observed.get(col) is None
    ]

    model_key = _select_model_key(observed)
    limitations: list[str] = [
        "Weather observations alone cannot reliably predict landslides; local slope angle, rock and soil geology, vegetation cover, drainage, and recent ground disturbance are decisive factors.",
        "This classifier was trained on a synthetic demonstration dataset for educational awareness, not on scientifically validated empirical landslide inventories.",
    ]

    if observed["slope_angle_deg"] is None:
        limitations.append(
            "Terrain slope angle was not provided, so local topography is not reflected in this estimate."
        )
    if observed["soil_moisture"] is None:
        limitations.append(
            "Soil moisture was unavailable from the weather API for this location and was excluded rather than replaced with an arbitrary value."
        )

    if model_key is None:
        required_missing = [
            feature_labels[col]
            for col in MINIMAL_WEATHER_FEATURES
            if observed.get(col) is None
        ]
        limitations.append(
            "Required weather inputs ("
            + ", ".join(required_missing)
            + ") were unavailable, so no model probability was generated."
        )
        return {
            "status": "insufficient_data",
            "risk_level": "INSUFFICIENT",
            "risk_category": "INSUFFICIENT DATA",
            "probability": None,
            "probability_pct": None,
            "confidence_explanation": (
                "Prediction omitted because core rainfall or humidity observations were unavailable. "
                "Missing values are never replaced with fabricated defaults."
            ),
            "model_variant": None,
            "features_used": [],
            "missing_features": missing_features,
            "contributing_factors": _describe_contributing_factors(observed),
            "limitations": limitations,
            "thresholds": thresholds,
        }

    model_entry = bundle["models"][model_key]
    estimator = model_entry["estimator"]
    used_features: list[str] = model_entry["features"]

    ignored_available = [
        feature_labels[col]
        for col in ALL_FEATURES
        if col not in used_features and observed.get(col) is not None
    ]
    if ignored_available:
        limitations.append(
            "Because one or more companion weather fields were unavailable, the reduced feature model excluded: "
            + ", ".join(ignored_available)
            + "."
        )

    input_frame = pd.DataFrame([{col: observed[col] for col in used_features}])
    probability = float(estimator.predict_proba(input_frame)[0, 1])
    probability = max(0.0, min(1.0, probability))
    risk_level = classify_probability(probability, thresholds)
    risk_category = f"{risk_level} RISK"

    low_pct = int(round(thresholds["low_max"] * 100))
    mod_pct = int(round(thresholds["moderate_max"] * 100))
    prob_pct = round(probability * 100.0, 1)

    confidence_explanation = (
        f"Random Forest estimated a {prob_pct:.1f}% susceptibility probability using "
        f"{len(used_features)} observed environmental features. Documented thresholds "
        f"classify <{low_pct}% as LOW RISK, {low_pct}%-{mod_pct - 1}% as MODERATE RISK, "
        f"and >={mod_pct}% as HIGH RISK. This probability reflects similarity to synthetic "
        f"demonstration patterns, not calibrated real-world landslide odds."
    )

    return {
        "status": "ok",
        "risk_level": risk_level,
        "risk_category": risk_category,
        "probability": round(probability, 4),
        "probability_pct": prob_pct,
        "confidence_explanation": confidence_explanation,
        "model_variant": model_key,
        "features_used": used_features,
        "missing_features": missing_features,
        "contributing_factors": _describe_contributing_factors(observed),
        "limitations": limitations,
        "thresholds": thresholds,
    }
