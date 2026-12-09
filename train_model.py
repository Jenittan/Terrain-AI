"""Training pipeline for the AI-Based Real-Time Landslide Survival Guide.

IMPORTANT SCIENTIFIC LIMITATION:
No standardized global empirical landslide dataset with synchronized hourly
Open-Meteo soil moisture, atmospheric pressure, and antecedent rainfall is
bundled with this repository. Therefore, this script generates a deterministic,
domain-inspired SYNTHETIC DEMONSTRATION DATASET (data/dataset.csv) to train and
evaluate the machine learning pipeline. Predictions from this model are
demonstration risk estimates only and are NOT scientifically validated
geotechnical predictions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "dataset.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "landslide_model.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"

ALL_FEATURES = [
    "rainfall_mm",
    "rainfall_24h_mm",
    "soil_moisture",
    "humidity_pct",
    "temperature_c",
    "pressure_hpa",
    "wind_speed_kmh",
    "slope_angle_deg",
]

WEATHER_FEATURES = [
    "rainfall_mm",
    "rainfall_24h_mm",
    "soil_moisture",
    "humidity_pct",
    "temperature_c",
    "pressure_hpa",
    "wind_speed_kmh",
]

WEATHER_NO_SOIL_FEATURES = [
    "rainfall_mm",
    "rainfall_24h_mm",
    "humidity_pct",
    "temperature_c",
    "pressure_hpa",
    "wind_speed_kmh",
]

FULL_NO_SOIL_FEATURES = [
    "rainfall_mm",
    "rainfall_24h_mm",
    "humidity_pct",
    "temperature_c",
    "pressure_hpa",
    "wind_speed_kmh",
    "slope_angle_deg",
]

MINIMAL_WEATHER_FEATURES = [
    "rainfall_mm",
    "rainfall_24h_mm",
    "humidity_pct",
]

TARGET_COLUMN = "landslide_susceptibility"

# Documented probability classification thresholds for LOW / MODERATE / HIGH RISK
RISK_THRESHOLDS = {
    "low_max": 0.35,       # p < 0.35 -> LOW RISK
    "moderate_max": 0.70,  # 0.35 <= p < 0.70 -> MODERATE RISK; p >= 0.70 -> HIGH RISK
}


def generate_synthetic_dataset(
    output_path: Path = DATA_PATH,
    n_samples: int = 3000,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a reproducible synthetic demonstration dataset and save to CSV."""
    rng = np.random.default_rng(seed)

    # Mix dry, moderate, and storm weather regimes for balanced coverage
    regime = rng.choice(["dry", "moderate", "storm"], size=n_samples, p=[0.40, 0.35, 0.25])

    rainfall_mm = np.zeros(n_samples)
    rainfall_24h_mm = np.zeros(n_samples)
    soil_moisture = np.zeros(n_samples)
    humidity_pct = np.zeros(n_samples)
    pressure_hpa = np.zeros(n_samples)
    wind_speed_kmh = np.zeros(n_samples)

    dry_mask = regime == "dry"
    mod_mask = regime == "moderate"
    storm_mask = regime == "storm"

    # Dry conditions
    n_dry = int(dry_mask.sum())
    rainfall_mm[dry_mask] = rng.exponential(scale=0.6, size=n_dry).clip(0.0, 5.0)
    rainfall_24h_mm[dry_mask] = rng.exponential(scale=4.0, size=n_dry).clip(0.0, 25.0)
    soil_moisture[dry_mask] = rng.normal(loc=0.18, scale=0.06, size=n_dry).clip(0.04, 0.36)
    humidity_pct[dry_mask] = rng.normal(loc=52.0, scale=14.0, size=n_dry).clip(18.0, 88.0)
    pressure_hpa[dry_mask] = rng.normal(loc=1016.0, scale=6.0, size=n_dry).clip(995.0, 1036.0)
    wind_speed_kmh[dry_mask] = rng.gamma(shape=2.0, scale=6.0, size=n_dry).clip(0.0, 45.0)

    # Moderate rainfall conditions
    n_mod = int(mod_mask.sum())
    rainfall_mm[mod_mask] = rng.gamma(shape=2.2, scale=4.0, size=n_mod).clip(0.5, 28.0)
    rainfall_24h_mm[mod_mask] = (
        rainfall_mm[mod_mask] * rng.uniform(2.5, 6.5, size=n_mod)
        + rng.normal(15.0, 10.0, size=n_mod)
    ).clip(5.0, 120.0)
    soil_moisture[mod_mask] = rng.normal(loc=0.33, scale=0.07, size=n_mod).clip(0.14, 0.50)
    humidity_pct[mod_mask] = rng.normal(loc=80.0, scale=9.0, size=n_mod).clip(50.0, 100.0)
    pressure_hpa[mod_mask] = rng.normal(loc=1007.0, scale=6.5, size=n_mod).clip(985.0, 1025.0)
    wind_speed_kmh[mod_mask] = rng.gamma(shape=2.5, scale=8.0, size=n_mod).clip(2.0, 65.0)

    # Heavy / prolonged storm conditions
    n_storm = int(storm_mask.sum())
    rainfall_mm[storm_mask] = rng.gamma(shape=3.0, scale=9.0, size=n_storm).clip(4.0, 85.0)
    rainfall_24h_mm[storm_mask] = (
        rainfall_mm[storm_mask] * rng.uniform(3.0, 7.5, size=n_storm)
        + rng.normal(45.0, 22.0, size=n_storm)
    ).clip(35.0, 320.0)
    soil_moisture[storm_mask] = rng.normal(loc=0.44, scale=0.06, size=n_storm).clip(0.26, 0.58)
    humidity_pct[storm_mask] = rng.normal(loc=92.0, scale=5.5, size=n_storm).clip(70.0, 100.0)
    pressure_hpa[storm_mask] = rng.normal(loc=996.0, scale=8.0, size=n_storm).clip(965.0, 1016.0)
    wind_speed_kmh[storm_mask] = rng.gamma(shape=3.0, scale=11.0, size=n_storm).clip(5.0, 105.0)

    temperature_c = rng.normal(loc=19.0, scale=8.5, size=n_samples).clip(-5.0, 42.0)
    slope_angle_deg = rng.beta(a=1.8, b=3.0, size=n_samples) * 58.0

    # Domain-inspired susceptibility logit (synthetic demonstration formula)
    # Combines short-term rainfall, antecedent 24h rain, soil saturation, slope,
    # low atmospheric pressure, humidity, and wind loading with stochastic noise.
    rain_term = 0.055 * rainfall_mm
    antecedent_term = 0.022 * rainfall_24h_mm
    saturation_term = 6.2 * (soil_moisture - 0.28)
    slope_term = 0.075 * (slope_angle_deg - 18.0)
    interaction_term = 0.0014 * rainfall_24h_mm * np.maximum(slope_angle_deg - 10.0, 0.0)
    humidity_term = 0.020 * (humidity_pct - 75.0)
    pressure_term = -0.025 * (pressure_hpa - 1010.0)
    wind_term = 0.012 * np.maximum(wind_speed_kmh - 25.0, 0.0)
    noise = rng.normal(loc=0.0, scale=0.85, size=n_samples)

    logit = (
        -2.75
        + rain_term
        + antecedent_term
        + saturation_term
        + slope_term
        + interaction_term
        + humidity_term
        + pressure_term
        + wind_term
        + noise
    )
    prob_event = 1.0 / (1.0 + np.exp(-logit))
    target = (rng.uniform(0.0, 1.0, size=n_samples) < prob_event).astype(int)

    df = pd.DataFrame(
        {
            "rainfall_mm": np.round(rainfall_mm, 2),
            "rainfall_24h_mm": np.round(rainfall_24h_mm, 2),
            "soil_moisture": np.round(soil_moisture, 4),
            "humidity_pct": np.round(humidity_pct, 1),
            "temperature_c": np.round(temperature_c, 1),
            "pressure_hpa": np.round(pressure_hpa, 1),
            "wind_speed_kmh": np.round(wind_speed_kmh, 1),
            "slope_angle_deg": np.round(slope_angle_deg, 1),
            TARGET_COLUMN: target,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def _evaluate_classifier(
    model: Any,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix."""
    y_pred = model.predict(x_test)
    y_prob = model.predict_proba(x_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_save_models(
    dataset_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    regenerate_data: bool = False,
) -> dict[str, Any]:
    """Train Random Forest and baseline Logistic Regression models and persist bundle."""
    if regenerate_data or not dataset_path.exists():
        df = generate_synthetic_dataset(dataset_path)
    else:
        df = pd.read_csv(dataset_path)

    x_all = df[ALL_FEATURES]
    y = df[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x_all,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    feature_subsets: dict[str, list[str]] = {
        "full_8": ALL_FEATURES,
        "weather_7": WEATHER_FEATURES,
        "full_no_soil_7": FULL_NO_SOIL_FEATURES,
        "weather_no_soil_6": WEATHER_NO_SOIL_FEATURES,
        "minimal_weather_3": MINIMAL_WEATHER_FEATURES,
    }

    trained_models: dict[str, Any] = {}
    subset_metrics: dict[str, dict[str, Any]] = {}

    for key, cols in feature_subsets.items():
        rf = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        rf.fit(x_train[cols], y_train)
        trained_models[key] = {
            "estimator": rf,
            "features": cols,
        }
        subset_metrics[key] = _evaluate_classifier(rf, x_test[cols], y_test)

    # Baseline comparison using Logistic Regression on full 8 features and weather-only 7 features
    baseline_full = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    baseline_full.fit(x_train[ALL_FEATURES], y_train)
    baseline_full_metrics = _evaluate_classifier(baseline_full, x_test[ALL_FEATURES], y_test)

    baseline_weather = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    baseline_weather.fit(x_train[WEATHER_FEATURES], y_train)
    baseline_weather_metrics = _evaluate_classifier(
        baseline_weather, x_test[WEATHER_FEATURES], y_test
    )

    rf_full = trained_models["full_8"]["estimator"]
    feature_importances_full = {
        feat: round(float(imp), 4)
        for feat, imp in zip(ALL_FEATURES, rf_full.feature_importances_)
    }
    rf_weather = trained_models["weather_7"]["estimator"]
    feature_importances_weather = {
        feat: round(float(imp), 4)
        for feat, imp in zip(WEATHER_FEATURES, rf_weather.feature_importances_)
    }

    positive_rate = round(float(y.mean()), 4)
    metadata = {
        "model_type": "RandomForestClassifier",
        "baseline_type": "LogisticRegression",
        "dataset_kind": "synthetic_demonstration",
        "dataset_note": (
            "Synthetic demonstration dataset generated with deterministic domain-inspired "
            "thresholds. Not empirically validated real-world landslide survey data."
        ),
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "positive_class_rate": positive_rate,
        "risk_thresholds": RISK_THRESHOLDS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "metrics": {
            "random_forest_full_8": subset_metrics["full_8"],
            "logistic_baseline_full_8": baseline_full_metrics,
            "random_forest_weather_7": subset_metrics["weather_7"],
            "logistic_baseline_weather_7": baseline_weather_metrics,
            "random_forest_weather_no_soil_6": subset_metrics["weather_no_soil_6"],
            "random_forest_full_no_soil_7": subset_metrics["full_no_soil_7"],
            "random_forest_minimal_weather_3": subset_metrics["minimal_weather_3"],
        },
        "feature_importances": {
            "full_8": feature_importances_full,
            "weather_7": feature_importances_weather,
        },
    }

    bundle = {
        "models": trained_models,
        "baseline_models": {
            "full_8": baseline_full,
            "weather_7": baseline_weather,
        },
        "metadata": metadata,
        "thresholds": RISK_THRESHOLDS,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)

    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


if __name__ == "__main__":
    summary = train_and_save_models(regenerate_data=True)
    print("=== Landslide Model Training Complete ===")
    print(f"Dataset rows: {summary['dataset_rows']} (Train: {summary['train_rows']}, Test: {summary['test_rows']})")
    print(f"Positive class rate: {summary['positive_class_rate']:.2%}")
    print("\n--- Random Forest (Full 8 Features) ---")
    print(json.dumps(summary["metrics"]["random_forest_full_8"], indent=2))
    print("\n--- Baseline Logistic Regression (Full 8 Features) ---")
    print(json.dumps(summary["metrics"]["logistic_baseline_full_8"], indent=2))
    print("\n--- Random Forest (Weather-Only 7 Features) ---")
    print(json.dumps(summary["metrics"]["random_forest_weather_7"], indent=2))
    print(f"\nModel saved to: {MODEL_PATH}")
