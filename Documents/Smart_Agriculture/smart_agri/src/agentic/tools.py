"""
src/agentic/tools.py
────────────────────────────────────────────────────────────────
Phase 5 – MCP Tool definitions used by the agent.

Tools:
  get_soil_moisture(farm_id)        → moisture % + status
  get_forecast(farm_id, days)       → weather forecast list
  adjust_irrigation(farm_id, mm)    → confirms irrigation action
  alert_farmer(farm_id, message)    → sends notification
  get_crop_status(farm_id)          → LSTM + CNN combined status
  apply_fertilizer(farm_id, params) → confirms fertilization
  apply_pest_control(farm_id, type) → confirms pest treatment
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]

# Seed for reproducible "sensor readings"
_rng = np.random.default_rng(42)


# ── Tool registry ─────────────────────────────────────────────

TOOL_REGISTRY: dict[str, callable] = {}


def tool(name: str):
    """Decorator to register a function as an agent tool."""
    def decorator(fn):
        TOOL_REGISTRY[name] = fn
        return fn
    return decorator


# ── Tool implementations ──────────────────────────────────────

@tool("get_soil_moisture")
def get_soil_moisture(farm_id: int, depth_cm: int = 30) -> dict:
    """
    Simulate soil moisture sensor reading.
    Returns moisture %, field capacity %, status.
    """
    random.seed(farm_id + depth_cm)
    moisture      = round(random.uniform(15, 65), 1)
    field_capacity = 55.0
    status = (
        "critical_dry" if moisture < 25 else
        "dry"          if moisture < 35 else
        "adequate"     if moisture < field_capacity else
        "saturated"
    )
    logger.info(f"[TOOL] get_soil_moisture(farm={farm_id}, depth={depth_cm}cm) → {moisture}%")
    return {
        "farm_id":       farm_id,
        "depth_cm":      depth_cm,
        "moisture_pct":  moisture,
        "field_capacity":field_capacity,
        "status":        status,
        "timestamp":     datetime.utcnow().isoformat(),
    }


@tool("get_forecast")
def get_forecast(farm_id: int, days: int = 7) -> dict:
    """
    Simulate a 7-day weather forecast.
    """
    random.seed(farm_id * 31)
    forecast = []
    for d in range(days):
        date = (datetime.utcnow() + timedelta(days=d)).strftime("%Y-%m-%d")
        forecast.append({
            "date":       date,
            "t_min":      round(random.uniform(18, 26), 1),
            "t_max":      round(random.uniform(30, 40), 1),
            "humidity":   round(random.uniform(45, 85), 1),
            "rainfall_mm":round(max(0, random.gauss(4, 5)), 1),
            "condition":  random.choice(["sunny","partly_cloudy","cloudy","rain"]),
        })
    logger.info(f"[TOOL] get_forecast(farm={farm_id}, days={days}) → {days} days")
    return {
        "farm_id":  farm_id,
        "forecast": forecast,
        "generated":datetime.utcnow().isoformat(),
    }


@tool("adjust_irrigation")
def adjust_irrigation(
    farm_id:    int,
    amount_mm:  float,
    method:     str = "drip",
    duration_hrs: float = 3.0,
) -> dict:
    """
    Simulate sending an irrigation command to field actuators.
    """
    logger.info(
        f"[TOOL] adjust_irrigation(farm={farm_id}, amount={amount_mm}mm, "
        f"method={method}, duration={duration_hrs}h)"
    )
    return {
        "status":      "command_sent",
        "farm_id":     farm_id,
        "amount_mm":   amount_mm,
        "method":      method,
        "duration_hrs":duration_hrs,
        "estimated_completion": (
            datetime.utcnow() + timedelta(hours=duration_hrs)
        ).isoformat(),
        "actuator_id": f"IRRIG-{farm_id:03d}",
    }


@tool("alert_farmer")
def alert_farmer(
    farm_id:  int,
    message:  str,
    priority: str = "medium",  # low | medium | high | urgent
) -> dict:
    """
    Simulate sending an alert to the farmer (SMS / app push notification).
    """
    logger.info(f"[TOOL] alert_farmer(farm={farm_id}, priority={priority}): {message[:60]}…")
    return {
        "status":      "notification_sent",
        "farm_id":     farm_id,
        "priority":    priority,
        "message":     message,
        "channel":     "sms+app_push",
        "sent_at":     datetime.utcnow().isoformat(),
    }


@tool("get_crop_status")
def get_crop_status(
    farm_id:   int,
    crop_type: str = "Rice",
) -> dict:
    """
    Aggregate LSTM health score + CNN status for a farm.
    Calls the FastAPI endpoints internally (simulated here).
    """
    random.seed(farm_id + 7)
    lstm_score = round(random.uniform(0.3, 0.95), 2)
    cnn_status = random.choice(["healthy", "stressed", "pest"])
    overall    = (
        "critical" if lstm_score < 0.4 or cnn_status == "pest" else
        "stressed" if lstm_score < 0.65 or cnn_status == "stressed" else
        "healthy"
    )
    logger.info(
        f"[TOOL] get_crop_status(farm={farm_id}, crop={crop_type}) → "
        f"LSTM={lstm_score}, CNN={cnn_status}, overall={overall}"
    )
    return {
        "farm_id":          farm_id,
        "crop_type":        crop_type,
        "lstm_health_score":lstm_score,
        "cnn_status":       cnn_status,
        "overall_status":   overall,
        "timestamp":        datetime.utcnow().isoformat(),
    }


@tool("apply_fertilizer")
def apply_fertilizer(
    farm_id:        int,
    fertilizer:     str = "urea",
    rate_kg_ha:     float = 60.0,
    method:         str = "broadcast",
) -> dict:
    """
    Simulate sending a fertilizer application command.
    """
    logger.info(
        f"[TOOL] apply_fertilizer(farm={farm_id}, {fertilizer} @ "
        f"{rate_kg_ha}kg/ha, {method})"
    )
    return {
        "status":       "command_sent",
        "farm_id":      farm_id,
        "fertilizer":   fertilizer,
        "rate_kg_ha":   rate_kg_ha,
        "method":       method,
        "scheduled_at": datetime.utcnow().isoformat(),
    }


@tool("apply_pest_control")
def apply_pest_control(
    farm_id:      int,
    treatment:    str = "neem_oil_3pct",
    application:  str = "foliar_spray",
    coverage_pct: float = 100.0,
) -> dict:
    """
    Simulate sending a pest-control treatment command.
    """
    logger.info(
        f"[TOOL] apply_pest_control(farm={farm_id}, treatment={treatment}, "
        f"{application}, coverage={coverage_pct}%)"
    )
    return {
        "status":       "command_sent",
        "farm_id":      farm_id,
        "treatment":    treatment,
        "application":  application,
        "coverage_pct": coverage_pct,
        "scheduled_at": datetime.utcnow().isoformat(),
    }


def call_tool(name: str, **kwargs: Any) -> dict:
    """Dispatch a tool call by name."""
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: '{name}'. Available: {list(TOOL_REGISTRY)}")
    return TOOL_REGISTRY[name](**kwargs)
