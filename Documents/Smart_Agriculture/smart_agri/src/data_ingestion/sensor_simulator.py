"""
sensor_simulator.py
────────────────────────────────────────────────────────────────
Simulates IoT sensor data for smart agriculture fields.

Generates:
  • data/raw/crop_data.csv        – per-reading farm records
  • data/raw/weather_timeseries.csv – 365-day daily weather per farm
  • data/synthetic/agriculture_notes.txt – mock research / farmer reports

Run:
    python -m src.data_ingestion.sensor_simulator
"""

from __future__ import annotations

import random
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from loguru import logger

# ── Paths ────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
SYNTH_DIR = ROOT / "data" / "synthetic"
RAW_DIR.mkdir(parents=True, exist_ok=True)
SYNTH_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────
RANDOM_SEED = 42
N_FARMS = 50
READINGS_PER_FARM = 200        # sensor readings per farm
START_DATE = datetime(2022, 1, 1)

CROP_TYPES = ["Rice", "Wheat", "Maize", "Sugarcane", "Cotton",
              "Soybean", "Tomato", "Potato", "Barley", "Millet"]

SOIL_TYPES = ["Sandy", "Loamy", "Clay", "Silty", "Peaty"]

# Realistic yield ranges (kg/ha) per crop
CROP_YIELD_PARAMS: dict[str, tuple[float, float]] = {
    "Rice":      (3500, 700),
    "Wheat":     (3000, 600),
    "Maize":     (5000, 900),
    "Sugarcane": (60000, 8000),
    "Cotton":    (1800, 400),
    "Soybean":   (2500, 500),
    "Tomato":    (30000, 5000),
    "Potato":    (25000, 4000),
    "Barley":    (2800, 550),
    "Millet":    (2000, 450),
}

rng = np.random.default_rng(RANDOM_SEED)


# ── Helper functions ──────────────────────────────────────────

def _growing_degree_days(t_min: float, t_max: float, t_base: float = 10.0) -> float:
    """GDD = max(0, ((T_max + T_min) / 2) - T_base)."""
    return max(0.0, (t_max + t_min) / 2.0 - t_base)


def _drought_stress_index(rainfall: float, evapotranspiration: float = 5.0) -> float:
    """DSI: ratio of water deficit; clamped to [0, 1]."""
    deficit = max(0.0, evapotranspiration - rainfall / 30.0)
    return float(np.clip(deficit / evapotranspiration, 0.0, 1.0))


def _yield_with_stress(
    base_mean: float,
    base_std: float,
    drought_idx: float,
    pest_pressure: float,
    nutrient_score: float,
) -> float:
    """
    Yield is reduced by drought, pest pressure, and nutrient deficiency.
    nutrient_score ∈ [0,1] where 1 = optimal, 0 = severely deficient.
    """
    raw = rng.normal(base_mean, base_std)
    stress_factor = (1.0 - 0.4 * drought_idx) * (1.0 - 0.3 * pest_pressure) * (0.5 + 0.5 * nutrient_score)
    return max(0.0, raw * stress_factor)


# ── Crop data simulator ───────────────────────────────────────

def simulate_crop_data() -> pd.DataFrame:
    """Generate crop_data.csv with all sensor + yield columns."""
    logger.info("Simulating crop sensor data …")
    records = []

    for farm_id in range(1, N_FARMS + 1):
        crop = random.choice(CROP_TYPES)
        soil = random.choice(SOIL_TYPES)
        base_mean, base_std = CROP_YIELD_PARAMS[crop]

        for i in range(READINGS_PER_FARM):
            ts = START_DATE + timedelta(days=i * 1.8)  # ~1.8 days between readings

            # Climate
            temperature = float(rng.normal(28, 6))           # °C
            humidity    = float(np.clip(rng.normal(65, 15), 20, 100))  # %
            rainfall    = float(np.clip(rng.exponential(4), 0, 60))    # mm/day

            # Soil nutrients (ppm / ratio)
            soil_pH = float(np.clip(rng.normal(6.5, 0.8), 4.5, 8.5))
            soil_N  = float(np.clip(rng.normal(140, 40), 50, 280))     # ppm
            soil_P  = float(np.clip(rng.normal(30,  10), 5, 80))       # ppm
            soil_K  = float(np.clip(rng.normal(200, 60), 80, 450))     # ppm

            # Derived features
            t_min = temperature - rng.uniform(3, 7)
            t_max = temperature + rng.uniform(3, 7)
            gdd     = _growing_degree_days(t_min, t_max)
            dsi     = _drought_stress_index(rainfall)
            pest    = float(np.clip(rng.beta(1.5, 5), 0, 1))           # pest pressure [0,1]
            nut_score = float(np.clip(
                (soil_N / 280 + soil_P / 80 + soil_K / 450) / 3.0, 0, 1
            ))

            yield_val = _yield_with_stress(base_mean, base_std, dsi, pest, nut_score)

            records.append({
                "farm_id":             farm_id,
                "timestamp":           ts.strftime("%Y-%m-%d %H:%M:%S"),
                "crop_type":           crop,
                "soil_type":           soil,
                "temperature":         round(temperature, 2),
                "humidity":            round(humidity, 2),
                "rainfall":            round(rainfall, 2),
                "soil_pH":             round(soil_pH, 2),
                "soil_N":              round(soil_N, 2),
                "soil_P":              round(soil_P, 2),
                "soil_K":              round(soil_K, 2),
                "growing_degree_days": round(gdd, 2),
                "drought_stress_index":round(dsi, 4),
                "pest_pressure":       round(pest, 4),
                "nutrient_score":      round(nut_score, 4),
                "yield_kg_per_ha":     round(yield_val, 2),
            })

    df = pd.DataFrame(records)
    out = RAW_DIR / "crop_data.csv"
    df.to_csv(out, index=False)
    logger.success(f"crop_data.csv  → {out}  [{len(df)} rows]")
    return df


# ── Weather time-series simulator ────────────────────────────

def simulate_weather_timeseries() -> pd.DataFrame:
    """Generate 365-day daily weather time-series for every farm."""
    logger.info("Simulating weather time-series …")
    rows = []

    for farm_id in range(1, N_FARMS + 1):
        lat_offset  = rng.uniform(-1, 1)    # slight regional variation
        for day in range(365):
            date = START_DATE + timedelta(days=day)
            doy  = date.timetuple().tm_yday

            # Seasonal temperature curve
            t_mean = 25 + 8 * np.sin(2 * np.pi * (doy - 80) / 365) + lat_offset
            t_min  = t_mean - rng.uniform(4, 8)
            t_max  = t_mean + rng.uniform(4, 8)

            humidity   = float(np.clip(rng.normal(60, 15), 15, 100))
            rainfall   = float(np.clip(rng.exponential(3.5), 0, 80))
            solar_rad  = float(np.clip(rng.normal(18, 4), 5, 30))     # MJ/m²/day
            wind_speed = float(np.clip(rng.normal(3, 1.5), 0, 15))    # m/s
            gdd        = _growing_degree_days(t_min, t_max)

            rows.append({
                "farm_id":      farm_id,
                "date":         date.strftime("%Y-%m-%d"),
                "day_of_year":  doy,
                "t_min":        round(t_min, 2),
                "t_max":        round(t_max, 2),
                "t_mean":       round(t_mean, 2),
                "humidity":     round(humidity, 2),
                "rainfall":     round(rainfall, 2),
                "solar_rad":    round(solar_rad, 2),
                "wind_speed":   round(wind_speed, 2),
                "gdd":          round(gdd, 2),
            })

    df = pd.DataFrame(rows)
    out = RAW_DIR / "weather_timeseries.csv"
    df.to_csv(out, index=False)
    logger.success(f"weather_timeseries.csv → {out}  [{len(df)} rows]")
    return df


# ── Agriculture notes generator ───────────────────────────────

NOTES_TEMPLATES = [
    # Research abstracts
    ("abstract", "Elevated nitrogen levels (>200 ppm) in {crop} fields consistently reduced {pest} infestation "
     "by 18% across trials conducted in Tamil Nadu during Kharif 2023. Soil pH maintained at 6.2–6.8 "
     "showed optimal NUTRIENT uptake. Recommendations: apply urea at 120 kg/ha split in three doses."),
    ("abstract", "Drought stress index above 0.6 in {crop} cultivation triggered early leaf senescence. "
     "Deficit irrigation scheduling reduced water use by 34% without significant yield loss. "
     "Growing degree days accumulation target: 1200 GDD for {crop} maturity."),
    ("abstract", "DISEASE pressure from {disease} was correlated with high humidity (>80%) and temperature "
     "above 30°C. Early detection using multispectral imaging showed 92% accuracy for stressed canopy "
     "classification. Preventive fungicide at tillering stage recommended."),
    # Farmer reports
    ("farmer_report", "Urgent pest alert: {pest} outbreak detected in block {block}. Approximately 30% "
     "of {crop} crop showing damage. Immediate foliar spray of neem oil (3%) advised. Contact "
     "field officer: +91-98765-43210."),
    ("farmer_report", "Nutrient deficiency observed: yellowing leaves in {crop} plot. Soil test shows "
     "low potassium ({k_val} ppm). Recommended MOP application at 60 kg/ha. Follow-up visit "
     "scheduled in 7 days. Normal_Update: irrigation schedule on track."),
    ("farmer_report", "Normal_Update: {crop} crop in field {block} showing healthy growth. Leaf area "
     "index estimated at 3.2. No pest or disease observed. Next fertilizer dose due in 10 days. "
     "Soil moisture at field capacity."),
    # Pest warnings
    ("pest_warning", "Urgent_Pest: Fall Armyworm ({pest}) sighting confirmed in district. Trap catch "
     "exceeds threshold (5 moths/trap/night). Deploy pheromone traps immediately. Spray "
     "Chlorpyrifos 20EC at 2.5 ml/litre. Nutrient_Deficiency: verify zinc levels in soil."),
    ("pest_warning", "Advisory: Brown Plant Hopper ({pest}) nymphs observed in {crop} nurseries. "
     "Avoid excessive nitrogen which promotes lush growth. Drain water from field for 3 days. "
     "Disease risk elevated due to current humidity levels: {humidity}%."),
]

PESTS    = ["Fall Armyworm", "Brown Plant Hopper", "Aphid", "Whitefly", "Stem Borer",
            "Leaf Curl Virus", "Thrips", "Mealybug"]
DISEASES = ["Blast", "Blight", "Rust", "Downy Mildew", "Fusarium Wilt", "Root Rot"]


def generate_agriculture_notes(n: int = 400) -> None:
    """Write mock research abstracts, farmer reports, and pest warnings."""
    logger.info("Generating agriculture_notes.txt …")
    lines: list[str] = []
    random.seed(RANDOM_SEED)

    for i in range(n):
        kind, template = random.choice(NOTES_TEMPLATES)
        note = template.format(
            crop    = random.choice(CROP_TYPES),
            pest    = random.choice(PESTS),
            disease = random.choice(DISEASES),
            block   = f"B-{random.randint(1, 20)}",
            k_val   = random.randint(50, 120),
            humidity= random.randint(70, 95),
        )
        lines.append(f"[{kind.upper()}_{i+1:04d}] {note}\n")

    out = SYNTH_DIR / "agriculture_notes.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    logger.success(f"agriculture_notes.txt → {out}  [{n} entries]")


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    random.seed(RANDOM_SEED)
    simulate_crop_data()
    simulate_weather_timeseries()
    generate_agriculture_notes()
    logger.success("Phase 0 data generation complete.")


if __name__ == "__main__":
    main()
