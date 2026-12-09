"""Automated unit and integration tests for the Landslide Survival Guide."""

from __future__ import annotations

import re
import unittest
from pathlib import Path
from unittest.mock import patch

import app as flask_app_module
from map_generator import build_map_context
from predict import load_model_bundle, predict_landslide_risk
from survival import OFFICIAL_PRIORITY_NOTICE, get_survival_guidance
from weather import (
    WeatherServiceError,
    WeatherValidationError,
    parse_open_meteo_payload,
    validate_coordinates,
)


class TestModelAndPrediction(unittest.TestCase):
    def test_model_bundle_loads(self) -> None:
        bundle = load_model_bundle()
        self.assertIn("models", bundle)
        self.assertIn("full_8", bundle["models"])
        self.assertIn("weather_7", bundle["models"])
        self.assertIn("metadata", bundle)

    def test_low_moderate_high_risk_categories(self) -> None:
        dry_weather = {
            "rainfall_mm": 0.0,
            "rainfall_24h_mm": 0.5,
            "soil_moisture": 0.12,
            "humidity_pct": 40.0,
            "temperature_c": 24.0,
            "pressure_hpa": 1020.0,
            "wind_speed_kmh": 8.0,
        }
        moderate_weather = {
            "rainfall_mm": 8.0,
            "rainfall_24h_mm": 48.0,
            "soil_moisture": 0.36,
            "humidity_pct": 86.0,
            "temperature_c": 19.0,
            "pressure_hpa": 1005.0,
            "wind_speed_kmh": 24.0,
        }
        extreme_weather = {
            "rainfall_mm": 42.0,
            "rainfall_24h_mm": 190.0,
            "soil_moisture": 0.50,
            "humidity_pct": 97.0,
            "temperature_c": 17.0,
            "pressure_hpa": 988.0,
            "wind_speed_kmh": 55.0,
        }

        res_low = predict_landslide_risk(dry_weather, slope_angle_deg=5.0)
        res_mod = predict_landslide_risk(moderate_weather, slope_angle_deg=20.0)
        res_high = predict_landslide_risk(extreme_weather, slope_angle_deg=38.0)

        self.assertEqual(res_low["risk_level"], "LOW")
        self.assertEqual(res_mod["risk_level"], "MODERATE")
        self.assertEqual(res_high["risk_level"], "HIGH")
        self.assertLess(res_low["probability"], res_mod["probability"])
        self.assertLess(res_mod["probability"], res_high["probability"])

    def test_missing_weather_values_handled_transparently(self) -> None:
        no_soil_weather = {
            "rainfall_mm": 5.0,
            "rainfall_24h_mm": 30.0,
            "soil_moisture": None,
            "humidity_pct": 82.0,
            "temperature_c": 20.0,
            "pressure_hpa": 1009.0,
            "wind_speed_kmh": 15.0,
        }
        res = predict_landslide_risk(no_soil_weather)
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["model_variant"], "weather_no_soil_6")
        self.assertIn("Soil moisture", res["missing_features"])
        self.assertIn("Terrain slope angle", res["missing_features"])

        insufficient_weather = {
            "rainfall_mm": None,
            "rainfall_24h_mm": None,
            "soil_moisture": None,
            "humidity_pct": 70.0,
            "temperature_c": 21.0,
            "pressure_hpa": 1012.0,
            "wind_speed_kmh": 10.0,
        }
        res_insuff = predict_landslide_risk(insufficient_weather)
        self.assertEqual(res_insuff["status"], "insufficient_data")
        self.assertEqual(res_insuff["risk_level"], "INSUFFICIENT")
        self.assertIsNone(res_insuff["probability"])


class TestWeatherAndMapAndSurvival(unittest.TestCase):
    def test_coordinate_validation(self) -> None:
        lat, lon = validate_coordinates("27.7172", "85.3240")
        self.assertEqual((lat, lon), (27.7172, 85.324))
        with self.assertRaises(WeatherValidationError):
            validate_coordinates(95.0, 10.0)
        with self.assertRaises(WeatherValidationError):
            validate_coordinates(10.0, -190.0)
        with self.assertRaises(WeatherValidationError):
            validate_coordinates("abc", "10.0")

    def test_open_meteo_payload_parsing_with_missing_soil(self) -> None:
        sample_payload = {
            "latitude": 47.6,
            "longitude": -122.3,
            "elevation": 56.0,
            "timezone": "America/Los_Angeles",
            "timezone_abbreviation": "PST",
            "current": {
                "time": "2026-12-08T10:00",
                "temperature_2m": 8.4,
                "relative_humidity_2m": 88,
                "pressure_msl": 1008.2,
                "surface_pressure": 1001.5,
                "wind_speed_10m": 16.5,
                "precipitation": 1.8,
                "rain": 1.8,
            },
            "hourly": {
                "time": [f"2026-12-07T{h:02d}:00" for h in range(24)]
                + [f"2026-12-08T{h:02d}:00" for h in range(24)],
                "precipitation": [0.5] * 48,
                "soil_moisture_0_to_1cm": [None] * 48,
                "soil_moisture_1_to_3cm": [None] * 48,
                "soil_moisture_3_to_9cm": [None] * 48,
            },
        }
        parsed = parse_open_meteo_payload(sample_payload, 47.6, -122.3)
        self.assertEqual(parsed["temperature_c"], 8.4)
        self.assertEqual(parsed["rainfall_24h_mm"], 12.0)
        self.assertEqual(parsed["forecast_rainfall_24h_mm"], 6.5)
        self.assertIsNone(parsed["soil_moisture"])
        self.assertIn("Soil moisture", parsed["missing_fields"])

    def test_survival_guidance_levels(self) -> None:
        for level in ("LOW", "MODERATE", "HIGH"):
            guide = get_survival_guidance(level)
            self.assertEqual(guide["level"], level)
            self.assertGreaterEqual(len(guide["actions"]), 3)
            self.assertEqual(guide["official_notice"], OFFICIAL_PRIORITY_NOTICE)

    def test_map_context_builder(self) -> None:
        ctx = build_map_context(47.6062, -122.3321, "Seattle, Washington, United States", "LOW RISK")
        self.assertTrue(ctx["has_location"])
        self.assertEqual(ctx["latitude"], 47.6062)
        bad_ctx = build_map_context("bad", "coords")
        self.assertFalse(bad_ctx["has_location"])
        self.assertIsNotNone(bad_ctx["error"])


class TestFlaskRoutesAndDesignSystem(unittest.TestCase):
    def setUp(self) -> None:
        flask_app_module.app.config["TESTING"] = True
        self.client = flask_app_module.app.test_client()

    def test_static_pages_load(self) -> None:
        for route in ("/", "/risk-check", "/safety-guide", "/map", "/about"):
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200, f"Route {route} failed")
        home_html = self.client.get("/").get_data(as_text=True)
        self.assertIn("Understand the Terrain.", home_html)
        self.assertIn("Be Ready for the Unexpected.", home_html)
        self.assertIn("topo-background.js", home_html)

    def test_assess_invalid_coordinates_returns_400_without_traceback(self) -> None:
        resp = self.client.post("/assess", data={"lat": "999", "lon": "10"})
        self.assertEqual(resp.status_code, 400)
        body = resp.get_data(as_text=True)
        self.assertIn("between -90 and 90", body)
        self.assertNotIn("Traceback", body)

    def test_assess_with_mocked_weather(self) -> None:
        fake_weather = {
            "latitude": 31.1048,
            "longitude": 77.1734,
            "elevation_m": 2205.0,
            "timezone": "Asia/Kolkata",
            "observation_time": "2026-12-08 10:00 IST",
            "last_updated": "2026-12-08 04:30 UTC",
            "temperature_c": 11.2,
            "humidity_pct": 84.0,
            "pressure_hpa": 1006.0,
            "wind_speed_kmh": 14.0,
            "rainfall_mm": 6.4,
            "rainfall_24h_mm": 44.0,
            "forecast_rainfall_24h_mm": 18.0,
            "soil_moisture": 0.35,
            "soil_moisture_note": "0-9 cm model grid average",
            "missing_fields": [],
            "source": "Open-Meteo Forecast API",
        }
        with patch("app.fetch_weather_data", return_value=fake_weather):
            resp = self.client.post(
                "/assess",
                data={
                    "lat": "31.1048",
                    "lon": "77.1734",
                    "location_name": "Shimla, Himachal Pradesh, India",
                },
            )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Shimla, Himachal Pradesh, India", html)
        self.assertIn("RISK", html)
        self.assertIn("Open Full Map", html)

    def test_api_error_handling_on_weather_failure(self) -> None:
        with patch("app.fetch_weather_data", side_effect=WeatherServiceError("Simulated timeout")):
            resp = self.client.post("/api/assess", json={"lat": 31.1, "lon": 77.1})
        self.assertEqual(resp.status_code, 400)
        data = resp.get_json()
        self.assertFalse(data["ok"])
        self.assertEqual(data["error"], "Simulated timeout")

    def test_css_strict_two_color_palette(self) -> None:
        css_text = (Path(__file__).resolve().parent.parent / "static" / "css" / "style.css").read_text(
            encoding="utf-8"
        )
        hex_colors = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{3,8}\b", css_text)}
        self.assertEqual(hex_colors, {"#183D32", "#F7F7F2"})


if __name__ == "__main__":
    unittest.main()
