"""Flask application for the AI-Based Real-Time Landslide Survival Guide."""

from __future__ import annotations

import logging
import os
from typing import Any

from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request

from map_generator import build_map_context
from predict import ModelNotFoundError, get_model_metadata, predict_landslide_risk
from survival import OFFICIAL_PRIORITY_NOTICE, get_all_survival_guides, get_survival_guidance
from weather import (
    WeatherServiceError,
    WeatherValidationError,
    fetch_weather_data,
    geocode_location,
    validate_coordinates,
)

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY") or os.urandom(24)


def _parse_optional_slope(raw_value: str | None) -> float | None:
    """Validate optional user-provided slope angle in degrees (0 to 75)."""
    if raw_value is None or str(raw_value).strip() == "":
        return None
    try:
        angle = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise WeatherValidationError(
            "Slope angle must be a valid number between 0 and 75 degrees."
        ) from exc
    if not (0.0 <= angle <= 75.0):
        raise WeatherValidationError(
            "Slope angle must be between 0 and 75 degrees."
        )
    return round(angle, 1)


def _resolve_location_inputs(
    lat_raw: str | None,
    lon_raw: str | None,
    city_raw: str | None,
    location_name_raw: str | None,
) -> tuple[float, float, str]:
    """Resolve either explicit coordinates or a manual location query into (lat, lon, name)."""
    has_coords = bool((lat_raw or "").strip() and (lon_raw or "").strip())
    if has_coords:
        lat, lon = validate_coordinates(lat_raw, lon_raw)
        clean_name = (location_name_raw or "").strip() or f"{lat:.4f}, {lon:.4f}"
        return lat, lon, clean_name

    city_query = (city_raw or "").strip()
    if not city_query:
        raise WeatherValidationError(
            "Please allow location detection or enter a city, town, or latitude, longitude pair."
        )

    matches = geocode_location(city_query, count=5)
    if not matches:
        raise WeatherValidationError(
            f"No matching locations were found for '{city_query}'. Try another city name or enter 'latitude, longitude'."
        )

    best = matches[0]
    return best["latitude"], best["longitude"], best["display_name"]


@app.route("/", methods=["GET"])
def index() -> str:
    """Render the home page with risk check controls and awareness overview."""
    return render_template(
        "index.html",
        active_page="home",
        official_notice=OFFICIAL_PRIORITY_NOTICE,
        error_message=None,
        city_query="",
        slope_angle="",
    )


@app.route("/risk-check", methods=["GET"])
def risk_check() -> str:
    """Render the risk check view focused on location selection."""
    return render_template(
        "index.html",
        active_page="risk_check",
        focus_risk_check=True,
        official_notice=OFFICIAL_PRIORITY_NOTICE,
        error_message=None,
        city_query="",
        slope_angle="",
    )


@app.route("/assess", methods=["GET", "POST"])
def assess() -> tuple[str, int] | str:
    """Fetch live Open-Meteo data, run ML risk estimation, and display results."""
    source_data = request.form if request.method == "POST" else request.args
    lat_raw = source_data.get("lat")
    lon_raw = source_data.get("lon")
    city_raw = source_data.get("city")
    location_name_raw = source_data.get("location_name")
    slope_raw = source_data.get("slope_angle")

    try:
        lat, lon, display_name = _resolve_location_inputs(
            lat_raw=lat_raw,
            lon_raw=lon_raw,
            city_raw=city_raw,
            location_name_raw=location_name_raw,
        )
        slope_angle = _parse_optional_slope(slope_raw)
        weather_data = fetch_weather_data(lat, lon)
        prediction = predict_landslide_risk(weather_data, slope_angle_deg=slope_angle)
        survival_guide = get_survival_guidance(prediction["risk_level"])
        map_context = build_map_context(
            latitude=weather_data["latitude"],
            longitude=weather_data["longitude"],
            location_name=display_name,
            risk_category=prediction["risk_category"],
        )
    except (WeatherValidationError, WeatherServiceError) as exc:
        return (
            render_template(
                "index.html",
                active_page="risk_check",
                focus_risk_check=True,
                official_notice=OFFICIAL_PRIORITY_NOTICE,
                error_message=str(exc),
                city_query=(city_raw or "").strip(),
                slope_angle=(slope_raw or "").strip(),
            ),
            400,
        )
    except ModelNotFoundError as exc:
        logger.error("Model missing during assessment: %s", exc)
        return (
            render_template(
                "index.html",
                active_page="risk_check",
                focus_risk_check=True,
                official_notice=OFFICIAL_PRIORITY_NOTICE,
                error_message="Prediction model is not initialized. Please run model training first.",
                city_query=(city_raw or "").strip(),
                slope_angle=(slope_raw or "").strip(),
            ),
            503,
        )
    except Exception:
        logger.exception("Unexpected error during /assess")
        return (
            render_template(
                "index.html",
                active_page="risk_check",
                focus_risk_check=True,
                official_notice=OFFICIAL_PRIORITY_NOTICE,
                error_message="An unexpected service error occurred while assessing risk. Please try again.",
                city_query=(city_raw or "").strip(),
                slope_angle=(slope_raw or "").strip(),
            ),
            500,
        )

    return render_template(
        "result.html",
        active_page="risk_check",
        location_name=display_name,
        slope_angle=slope_angle,
        weather=weather_data,
        prediction=prediction,
        survival=survival_guide,
        map_context=map_context,
    )


@app.route("/safety-guide", methods=["GET"])
def safety_guide() -> str:
    """Render the structured landslide survival and preparedness guide."""
    guides = get_all_survival_guides()
    return render_template(
        "safety_guide.html",
        active_page="safety_guide",
        guides=guides,
    )


@app.route("/map", methods=["GET"])
def map_view() -> str:
    """Render the interactive OpenStreetMap page for the selected or searched location."""
    lat_raw = request.args.get("lat")
    lon_raw = request.args.get("lon")
    location_name = request.args.get("location")
    risk_category = request.args.get("risk")
    city_raw = request.args.get("city")

    lookup_error: str | None = None
    if city_raw and not (lat_raw and lon_raw):
        try:
            matches = geocode_location(city_raw, count=1)
            if not matches:
                lookup_error = f"No location match found for '{city_raw}'."
            else:
                lat_raw = str(matches[0]["latitude"])
                lon_raw = str(matches[0]["longitude"])
                location_name = matches[0]["display_name"]
        except WeatherServiceError as exc:
            lookup_error = str(exc)

    map_context = build_map_context(
        latitude=lat_raw,
        longitude=lon_raw,
        location_name=location_name,
        risk_category=risk_category,
    )
    if lookup_error and not map_context.get("error"):
        map_context["error"] = lookup_error

    return render_template(
        "map.html",
        active_page="map",
        map_context=map_context,
        city_query=(city_raw or "").strip(),
    )


@app.route("/about", methods=["GET"])
def about() -> str:
    """Render project methodology, ML evaluation metrics, and limitations."""
    metadata: dict[str, Any] = {}
    model_error: str | None = None
    try:
        metadata = get_model_metadata()
    except ModelNotFoundError:
        model_error = "Model metrics are unavailable until train_model.py is executed."
    except Exception:
        logger.exception("Error loading model metadata for /about")
        model_error = "Unable to load model metadata."

    return render_template(
        "about.html",
        active_page="about",
        metadata=metadata,
        model_error=model_error,
        official_notice=OFFICIAL_PRIORITY_NOTICE,
    )


@app.route("/api/geocode", methods=["GET"])
def api_geocode() -> Any:
    """Return geocoded coordinate candidates as JSON for manual location lookup."""
    query = request.args.get("q", "")
    try:
        results = geocode_location(query, count=5)
    except WeatherValidationError as exc:
        return jsonify({"ok": False, "error": str(exc), "results": []}), 400
    except WeatherServiceError as exc:
        return jsonify({"ok": False, "error": str(exc), "results": []}), 502
    return jsonify({"ok": True, "results": results})


@app.route("/api/assess", methods=["GET", "POST"])
def api_assess() -> Any:
    """JSON assessment endpoint returning weather, risk prediction, and survival guidance."""
    payload = request.get_json(silent=True) if request.is_json else None
    source = payload if isinstance(payload, dict) else request.values

    try:
        lat, lon, display_name = _resolve_location_inputs(
            lat_raw=str(source.get("lat")) if source.get("lat") is not None else None,
            lon_raw=str(source.get("lon")) if source.get("lon") is not None else None,
            city_raw=source.get("city"),
            location_name_raw=source.get("location_name"),
        )
        slope_raw = source.get("slope_angle")
        slope_angle = _parse_optional_slope(str(slope_raw) if slope_raw is not None else None)
        weather_data = fetch_weather_data(lat, lon)
        prediction = predict_landslide_risk(weather_data, slope_angle_deg=slope_angle)
        survival_guide = get_survival_guidance(prediction["risk_level"])
        map_context = build_map_context(
            latitude=weather_data["latitude"],
            longitude=weather_data["longitude"],
            location_name=display_name,
            risk_category=prediction["risk_category"],
        )
        return jsonify(
            {
                "ok": True,
                "location_name": display_name,
                "weather": weather_data,
                "prediction": prediction,
                "survival": survival_guide,
                "map": map_context,
            }
        )
    except (WeatherValidationError, WeatherServiceError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except ModelNotFoundError:
        return jsonify({"ok": False, "error": "Model artifact not found. Run train_model.py."}), 503
    except Exception:
        logger.exception("Unexpected error in /api/assess")
        return jsonify({"ok": False, "error": "Internal server error."}), 500


@app.errorhandler(404)
def not_found(_err: Any) -> tuple[str, int]:
    """Handle missing routes cleanly without exposing internals."""
    return (
        render_template(
            "index.html",
            active_page="home",
            official_notice=OFFICIAL_PRIORITY_NOTICE,
            error_message="The requested page could not be found.",
            city_query="",
            slope_angle="",
        ),
        404,
    )


@app.errorhandler(500)
def internal_error(_err: Any) -> tuple[str, int]:
    """Handle server errors cleanly without exposing stack traces."""
    return (
        render_template(
            "index.html",
            active_page="home",
            official_notice=OFFICIAL_PRIORITY_NOTICE,
            error_message="An unexpected error occurred while processing your request.",
            city_query="",
            slope_angle="",
        ),
        500,
    )


if __name__ == "__main__":
    debug_enabled = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    app.run(host=host, port=port, debug=debug_enabled)
