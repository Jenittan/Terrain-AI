"""Open-Meteo weather and geocoding API integration.

Retrieves live meteorological observations, recent 24-hour precipitation,
24-hour forecast precipitation, and soil moisture dynamically for any valid
latitude and longitude without hardcoded locations or API keys.
"""

from __future__ import annotations

import math
import os
import re
from datetime import datetime, timezone
from typing import Any

import requests

FORECAST_API_URL = os.environ.get(
    "OPEN_METEO_FORECAST_URL",
    "https://api.open-meteo.com/v1/forecast",
)
GEOCODING_API_URL = os.environ.get(
    "OPEN_METEO_GEOCODING_URL",
    "https://geocoding-api.open-meteo.com/v1/search",
)
DEFAULT_TIMEOUT_SECONDS = int(os.environ.get("WEATHER_API_TIMEOUT", "10"))

COORDINATE_PAIR_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*$"
)


class WeatherServiceError(Exception):
    """Raised when weather or geocoding data cannot be retrieved or validated."""


class WeatherValidationError(WeatherServiceError):
    """Raised when user-supplied coordinates or location inputs are invalid."""


def validate_coordinates(latitude: Any, longitude: Any) -> tuple[float, float]:
    """Validate and normalize geographic coordinates."""
    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError) as exc:
        raise WeatherValidationError(
            "Latitude and longitude must be valid numeric coordinates."
        ) from exc

    if not (math.isfinite(lat) and math.isfinite(lon)):
        raise WeatherValidationError("Coordinates must be finite numbers.")
    if not (-90.0 <= lat <= 90.0):
        raise WeatherValidationError("Latitude must be between -90 and 90 degrees.")
    if not (-180.0 <= lon <= 180.0):
        raise WeatherValidationError("Longitude must be between -180 and 180 degrees.")

    return round(lat, 5), round(lon, 5)


def _safe_float(value: Any) -> float | None:
    """Convert value to float if valid and finite, otherwise return None."""
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def geocode_location(
    query: str,
    count: int = 5,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Resolve a city/place name or 'lat, lon' string into candidate coordinates."""
    if not isinstance(query, str):
        raise WeatherValidationError("Location query must be text.")

    cleaned = query.strip()
    if len(cleaned) < 2 or len(cleaned) > 120:
        raise WeatherValidationError(
            "Please enter a location name between 2 and 120 characters."
        )

    coord_match = COORDINATE_PAIR_RE.match(cleaned)
    if coord_match:
        lat, lon = validate_coordinates(coord_match.group(1), coord_match.group(2))
        return [
            {
                "name": f"{lat:.4f}, {lon:.4f}",
                "admin1": "",
                "country": "Coordinates",
                "latitude": lat,
                "longitude": lon,
                "elevation": None,
                "display_name": f"Coordinates ({lat:.4f}, {lon:.4f})",
            }
        ]

    params = {
        "name": cleaned,
        "count": max(1, min(int(count), 10)),
        "language": "en",
        "format": "json",
    }

    try:
        response = requests.get(GEOCODING_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise WeatherServiceError(
            "Location lookup timed out while contacting the geocoding service."
        ) from exc
    except requests.RequestException as exc:
        raise WeatherServiceError(
            "Unable to reach the geocoding service. Please check your connection or enter coordinates directly."
        ) from exc
    except ValueError as exc:
        raise WeatherServiceError(
            "Received an unexpected response from the geocoding service."
        ) from exc

    results = payload.get("results") or []
    normalized: list[dict[str, Any]] = []
    for item in results:
        lat_raw = item.get("latitude")
        lon_raw = item.get("longitude")
        if lat_raw is None or lon_raw is None:
            continue
        lat, lon = validate_coordinates(lat_raw, lon_raw)
        parts = [item.get("name"), item.get("admin1"), item.get("country")]
        display_name = ", ".join(str(p) for p in parts if p)
        normalized.append(
            {
                "name": str(item.get("name") or display_name),
                "admin1": str(item.get("admin1") or ""),
                "country": str(item.get("country") or ""),
                "latitude": lat,
                "longitude": lon,
                "elevation": _safe_float(item.get("elevation")),
                "display_name": display_name or f"{lat:.4f}, {lon:.4f}",
            }
        )

    return normalized


def _find_current_hour_index(hourly_times: list[str], current_time: str | None) -> int | None:
    """Locate the index in hourly_times matching current_time (YYYY-MM-DDTHH)."""
    if not hourly_times:
        return None
    if current_time and len(current_time) >= 13:
        hour_prefix = current_time[:13]
        for idx, ts in enumerate(hourly_times):
            if isinstance(ts, str) and ts.startswith(hour_prefix):
                return idx
        # Fallback: latest timestamp <= current_time
        for idx in range(len(hourly_times) - 1, -1, -1):
            if str(hourly_times[idx]) <= current_time:
                return idx
    return len(hourly_times) // 2


def _sum_window(values: list[Any], start: int, end: int, min_valid: int = 6) -> float | None:
    """Sum numeric entries in values[start:end] without inventing missing readings."""
    if not values or end <= start:
        return None
    bounded_start = max(0, start)
    bounded_end = min(len(values), end)
    valid = [_safe_float(values[i]) for i in range(bounded_start, bounded_end)]
    numeric = [v for v in valid if v is not None]
    if len(numeric) < min_valid:
        return None
    return round(float(sum(numeric)), 2)


def _extract_soil_moisture(
    hourly: dict[str, Any],
    current_idx: int | None,
) -> tuple[float | None, str | None]:
    """Extract shallow soil moisture (0-9 cm average) at current hour if available."""
    if current_idx is None:
        return None, None

    layer_keys = [
        "soil_moisture_0_to_1cm",
        "soil_moisture_1_to_3cm",
        "soil_moisture_3_to_9cm",
    ]
    # Check current hour and up to 2 hours prior if the current hour is null
    for offset in (0, -1, -2):
        idx = current_idx + offset
        if idx < 0:
            continue
        readings: list[float] = []
        for key in layer_keys:
            series = hourly.get(key)
            if isinstance(series, list) and idx < len(series):
                val = _safe_float(series[idx])
                if val is not None:
                    readings.append(val)
        if readings:
            note = "0-9 cm model grid average" if offset == 0 else f"0-9 cm average ({abs(offset)}h prior)"
            return round(float(sum(readings) / len(readings)), 4), note

    return None, None


def parse_open_meteo_payload(
    payload: dict[str, Any],
    latitude: float,
    longitude: float,
) -> dict[str, Any]:
    """Parse an Open-Meteo forecast JSON payload into structured weather metrics."""
    if not isinstance(payload, dict) or "current" not in payload:
        raise WeatherServiceError(
            "Weather service returned an incomplete payload."
        )

    current = payload.get("current") or {}
    hourly = payload.get("hourly") or {}
    hourly_times = hourly.get("time") or []
    current_time = current.get("time")
    current_idx = _find_current_hour_index(hourly_times, current_time)

    temperature_c = _safe_float(current.get("temperature_2m"))
    humidity_pct = _safe_float(current.get("relative_humidity_2m"))
    pressure_msl = _safe_float(current.get("pressure_msl"))
    surface_pressure = _safe_float(current.get("surface_pressure"))
    pressure_hpa = pressure_msl if pressure_msl is not None else surface_pressure
    wind_speed_kmh = _safe_float(current.get("wind_speed_10m"))

    precipitation_mm = _safe_float(current.get("precipitation"))
    if precipitation_mm is None:
        precipitation_mm = _safe_float(current.get("rain"))

    hourly_precip = hourly.get("precipitation") or hourly.get("rain") or []
    rainfall_24h_mm: float | None = None
    forecast_rainfall_24h_mm: float | None = None
    if current_idx is not None and hourly_precip:
        rainfall_24h_mm = _sum_window(
            hourly_precip,
            start=current_idx - 23,
            end=current_idx + 1,
            min_valid=12,
        )
        forecast_rainfall_24h_mm = _sum_window(
            hourly_precip,
            start=current_idx + 1,
            end=current_idx + 25,
            min_valid=12,
        )

    soil_moisture, soil_moisture_note = _extract_soil_moisture(hourly, current_idx)

    missing_fields: list[str] = []
    field_checks = [
        ("temperature_c", temperature_c, "Temperature"),
        ("humidity_pct", humidity_pct, "Relative humidity"),
        ("pressure_hpa", pressure_hpa, "Atmospheric pressure"),
        ("wind_speed_kmh", wind_speed_kmh, "Wind speed"),
        ("rainfall_mm", precipitation_mm, "Current precipitation"),
        ("rainfall_24h_mm", rainfall_24h_mm, "24-hour rainfall accumulation"),
        ("soil_moisture", soil_moisture, "Soil moisture"),
    ]
    for _, value, label in field_checks:
        if value is None:
            missing_fields.append(label)

    tz_abbr = payload.get("timezone_abbreviation") or ""
    tz_name = payload.get("timezone") or "UTC"
    fetched_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    observation_time = (
        f"{str(current_time).replace('T', ' ')} {tz_abbr}".strip()
        if current_time
        else fetched_utc
    )

    return {
        "latitude": round(float(payload.get("latitude", latitude)), 5),
        "longitude": round(float(payload.get("longitude", longitude)), 5),
        "elevation_m": _safe_float(payload.get("elevation")),
        "timezone": tz_name,
        "observation_time": observation_time,
        "last_updated": fetched_utc,
        "temperature_c": round(temperature_c, 1) if temperature_c is not None else None,
        "humidity_pct": round(humidity_pct, 1) if humidity_pct is not None else None,
        "pressure_hpa": round(pressure_hpa, 1) if pressure_hpa is not None else None,
        "wind_speed_kmh": round(wind_speed_kmh, 1) if wind_speed_kmh is not None else None,
        "rainfall_mm": round(precipitation_mm, 2) if precipitation_mm is not None else None,
        "rainfall_24h_mm": rainfall_24h_mm,
        "forecast_rainfall_24h_mm": forecast_rainfall_24h_mm,
        "soil_moisture": soil_moisture,
        "soil_moisture_note": soil_moisture_note,
        "missing_fields": missing_fields,
        "source": "Open-Meteo Forecast API",
    }


def fetch_weather_data(
    latitude: Any,
    longitude: Any,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch live weather and soil moisture data from Open-Meteo for dynamic coordinates."""
    lat, lon = validate_coordinates(latitude, longitude)

    params = {
        "latitude": lat,
        "longitude": lon,
        "current": (
            "temperature_2m,relative_humidity_2m,surface_pressure,"
            "pressure_msl,wind_speed_10m,precipitation,rain"
        ),
        "hourly": (
            "precipitation,rain,soil_moisture_0_to_1cm,"
            "soil_moisture_1_to_3cm,soil_moisture_3_to_9cm"
        ),
        "past_days": 2,
        "forecast_days": 2,
        "timezone": "auto",
    }

    try:
        response = requests.get(FORECAST_API_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.Timeout as exc:
        raise WeatherServiceError(
            "Weather API request timed out. Please try again in a moment."
        ) from exc
    except requests.RequestException as exc:
        raise WeatherServiceError(
            "Unable to retrieve weather data from Open-Meteo. Check network connectivity and try again."
        ) from exc
    except ValueError as exc:
        raise WeatherServiceError(
            "Weather API returned invalid JSON data."
        ) from exc

    if isinstance(payload, dict) and payload.get("error"):
        reason = payload.get("reason") or "Unknown API error"
        raise WeatherServiceError(f"Weather API error: {reason}")

    return parse_open_meteo_payload(payload, lat, lon)
