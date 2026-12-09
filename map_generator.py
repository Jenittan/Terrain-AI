"""Map configuration helper for Leaflet + OpenStreetMap rendering.

Validates coordinates and produces simple, verifiable map context without
fabricating unverified landslide hazard polygons or danger zones.
"""

from __future__ import annotations

from typing import Any

from weather import WeatherValidationError, validate_coordinates

DEFAULT_ZOOM_WITH_LOCATION = 12
DEFAULT_ZOOM_WORLD = 2
OSM_TILE_URL = "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTRIBUTION = "&copy; OpenStreetMap contributors"


def build_map_context(
    latitude: Any = None,
    longitude: Any = None,
    location_name: str | None = None,
    risk_category: str | None = None,
) -> dict[str, Any]:
    """Build validated map configuration for Leaflet OpenStreetMap view."""
    has_location = (
        latitude is not None
        and longitude is not None
        and str(latitude).strip() != ""
        and str(longitude).strip() != ""
    )

    if not has_location:
        return {
            "has_location": False,
            "latitude": 20.0,
            "longitude": 0.0,
            "zoom": DEFAULT_ZOOM_WORLD,
            "location_name": "No location selected",
            "risk_category": None,
            "tile_url": OSM_TILE_URL,
            "attribution": OSM_ATTRIBUTION,
            "disclaimer": (
                "Map displays OpenStreetMap base geography only. No landslide hazard "
                "zones are drawn because verified local geological survey polygons are not included."
            ),
            "error": None,
        }

    try:
        lat, lon = validate_coordinates(latitude, longitude)
    except WeatherValidationError as exc:
        return {
            "has_location": False,
            "latitude": 20.0,
            "longitude": 0.0,
            "zoom": DEFAULT_ZOOM_WORLD,
            "location_name": "Invalid coordinates",
            "risk_category": None,
            "tile_url": OSM_TILE_URL,
            "attribution": OSM_ATTRIBUTION,
            "disclaimer": (
                "Map displays OpenStreetMap base geography only. No landslide hazard "
                "zones are drawn because verified local geological survey polygons are not included."
            ),
            "error": str(exc),
        }

    clean_name = (location_name or "").strip() or f"{lat:.4f}, {lon:.4f}"
    clean_risk = (risk_category or "").strip().upper() or None

    return {
        "has_location": True,
        "latitude": lat,
        "longitude": lon,
        "zoom": DEFAULT_ZOOM_WITH_LOCATION,
        "location_name": clean_name[:120],
        "risk_category": clean_risk,
        "tile_url": OSM_TILE_URL,
        "attribution": OSM_ATTRIBUTION,
        "disclaimer": (
            "Marker indicates the selected query coordinates on OpenStreetMap. "
            "This map does not depict verified landslide susceptibility zones or local slope stability."
        ),
        "error": None,
    }
