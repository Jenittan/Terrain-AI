"""Risk-tier survival guidance and emergency preparedness instructions.

Provides practical safety guidance aligned with LOW, MODERATE, and HIGH
landslide risk categories, along with emergency preparedness checklists and
clear reminders that official government alerts always supersede this tool.
"""

from __future__ import annotations

from typing import Any

OFFICIAL_PRIORITY_NOTICE = (
    "Official government alerts, meteorological warnings, and local civil defense "
    "or emergency services always take priority over this application's estimated risk."
)

RISK_GUIDES: dict[str, dict[str, Any]] = {
    "LOW": {
        "category": "LOW RISK",
        "level": "LOW",
        "summary": (
            "Current weather inputs indicate relatively low short-term meteorological "
            "trigger potential. Routine preparedness and local awareness remain important."
        ),
        "actions": [
            "Stay informed about local weather forecasts and regional rainfall outlooks.",
            "Monitor official advisories from national meteorological and disaster agencies.",
            "Learn local evacuation routes, safe assembly points, and emergency contacts in advance.",
            "Keep drainage channels around homes and driveways clear of debris.",
        ],
    },
    "MODERATE": {
        "category": "MODERATE RISK",
        "level": "MODERATE",
        "summary": (
            "Observed precipitation, humidity, or ground saturation suggest elevated "
            "susceptibility in sloped or poorly drained areas. Prepare to act if conditions worsen."
        ),
        "actions": [
            "Remain alert to rapid changes in rainfall intensity and local ground conditions.",
            "Prepare essential supplies including water, flashlight, medications, and key documents.",
            "Follow local authority instructions and monitor official weather bulletins closely.",
            "Avoid unnecessary travel through known landslide-prone corridors, steep road cuts, and valleys.",
            "Watch for warning signs near slopes such as new ground cracks, tilting trees, or muddy runoff.",
        ],
    },
    "HIGH": {
        "category": "HIGH RISK",
        "level": "HIGH",
        "summary": (
            "Severe rainfall accumulation, elevated soil saturation, or storm conditions "
            "indicate high weather-driven susceptibility. Prioritize immediate personal safety."
        ),
        "actions": [
            "Follow official evacuation orders immediately without delay.",
            "Move away from steep slopes, embankments, drainage gullies, and landslide-prone locations when safe.",
            "Avoid crossing active landslide areas, flooded roads, or debris flows.",
            "Contact local emergency services if anyone is trapped, injured, or in immediate danger.",
            "Never return to an affected area until qualified authorities declare it safe.",
        ],
    },
    "INSUFFICIENT": {
        "category": "INSUFFICIENT DATA",
        "level": "INSUFFICIENT",
        "summary": (
            "Required meteorological inputs were unavailable to compute a model estimate. "
            "Rely directly on official local advisories and visual site awareness."
        ),
        "actions": [
            "Check official national weather and geological hazard advisories for your area.",
            "Stay alert during heavy or prolonged rain if you are near steep slopes or embankments.",
            "Keep emergency contacts and local evacuation routes accessible.",
        ],
    },
}

PREPAREDNESS_CHECKLIST: list[dict[str, Any]] = [
    {
        "title": "Before Heavy Rain",
        "points": [
            "Identify safe ground away from steep slopes, retaining walls, and drainage channels.",
            "Store essential documents, drinking water, first-aid items, flashlight, and backup phone battery.",
            "Note local emergency telephone numbers and official municipal alert channels.",
        ],
    },
    {
        "title": "Physical Warning Signs",
        "points": [
            "Sudden appearance of cracks on paved roads, foundations, or hillsides.",
            "Doors or windows sticking abruptly, or utility poles and trees beginning to tilt.",
            "Abrupt changes in stream flow, or clear water turning muddy during rainfall.",
            "Faint rumbling sounds or cracking noises from nearby slopes.",
        ],
    },
    {
        "title": "If Caught Indoors Without Safe Exit",
        "points": [
            "Move to an upper floor or interior room on the side furthest from the slope if instructed or trapped.",
            "Curl into a tight protective position and shield your head and neck if debris strikes.",
            "Listen for emergency instructions via radio or mobile alerts once immediate movement stops.",
        ],
    },
]


def get_survival_guidance(risk_level: str) -> dict[str, Any]:
    """Return structured survival instructions for LOW, MODERATE, HIGH, or INSUFFICIENT."""
    normalized = (risk_level or "").strip().upper()
    if normalized.endswith(" RISK"):
        normalized = normalized[:-5].strip()
    guide = RISK_GUIDES.get(normalized, RISK_GUIDES["INSUFFICIENT"])
    return {
        "category": guide["category"],
        "level": guide["level"],
        "summary": guide["summary"],
        "actions": list(guide["actions"]),
        "official_notice": OFFICIAL_PRIORITY_NOTICE,
        "preparedness": PREPAREDNESS_CHECKLIST,
    }


def get_all_survival_guides() -> dict[str, Any]:
    """Return all risk-level guides and general preparedness sections for the Safety Guide page."""
    return {
        "official_notice": OFFICIAL_PRIORITY_NOTICE,
        "tiers": [RISK_GUIDES["LOW"], RISK_GUIDES["MODERATE"], RISK_GUIDES["HIGH"]],
        "preparedness": PREPAREDNESS_CHECKLIST,
    }
