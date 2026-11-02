"""
src/preprocessing/cleaner.py
────────────────────────────────────────────────────────────────
Data cleaning pipeline:
  • Detect and impute missing values (KNN imputation for numeric,
    mode for categorical)
  • Remove duplicate rows
  • Clip outliers (IQR-based)
  • Forward-fill time-series weather data
  • Persist cleaned artefacts to data/processed/

Usage:
    from src.preprocessing.cleaner import clean_crop_data, clean_weather_data
    df_clean = clean_crop_data()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from loguru import logger

ROOT         = Path(__file__).resolve().parents[2]
RAW_DIR      = ROOT / "data" / "raw"
PROCESSED    = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "temperature", "humidity", "rainfall",
    "soil_pH", "soil_N", "soil_P", "soil_K",
    "growing_degree_days", "drought_stress_index",
    "pest_pressure", "nutrient_score",
]
TARGET = "yield_kg_per_ha"


# ── Helpers ───────────────────────────────────────────────────

def _clip_iqr(df: pd.DataFrame, cols: list[str], factor: float = 3.0) -> pd.DataFrame:
    """Replace values outside [Q1 - factor*IQR, Q3 + factor*IQR] with NaN then re-impute."""
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - factor * iqr, q3 + factor * iqr
        n_clipped = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_clipped:
            logger.debug(f"  {col}: clipping {n_clipped} outlier(s) [{lo:.2f}, {hi:.2f}]")
            df[col] = df[col].clip(lower=lo, upper=hi)
    return df


def _knn_impute(df: pd.DataFrame, cols: list[str], n_neighbors: int = 5) -> pd.DataFrame:
    """KNN imputation on numeric columns."""
    missing = df[cols].isnull().sum()
    cols_with_na = missing[missing > 0].index.tolist()
    if not cols_with_na:
        return df
    logger.info(f"  KNN imputing {len(cols_with_na)} column(s): {cols_with_na}")
    imputer = KNNImputer(n_neighbors=n_neighbors)
    df[cols] = imputer.fit_transform(df[cols])
    return df


# ── Main cleaning functions ───────────────────────────────────

def clean_crop_data(path: Path | None = None) -> pd.DataFrame:
    """
    Load raw crop_data.csv, clean it, and save to processed/crop_data_clean.csv.

    Steps:
      1. Drop exact duplicates
      2. Clip IQR outliers
      3. KNN impute missing numerics
      4. Mode-fill missing categoricals
      5. Parse timestamps
      6. Sort by farm_id, timestamp
    """
    src = path or (RAW_DIR / "crop_data.csv")
    if not src.exists():
        raise FileNotFoundError(
            f"Raw data not found: {src}\n"
            "Run: python -m src.data_ingestion.sensor_simulator"
        )

    logger.info(f"Loading crop data from {src} …")
    df = pd.read_csv(src)
    logger.info(f"  Shape before cleaning: {df.shape}")

    # ── 1. Drop duplicates ────────────────────────────────────
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info(f"  Dropped {n_before - len(df)} duplicate rows.")

    # ── 2. Clip IQR outliers ──────────────────────────────────
    df = _clip_iqr(df, NUMERIC_FEATURES + [TARGET])

    # ── 3. KNN impute ─────────────────────────────────────────
    df = _knn_impute(df, NUMERIC_FEATURES + [TARGET])

    # ── 4. Categorical fill ───────────────────────────────────
    for col in ["crop_type", "soil_type"]:
        if col in df.columns:
            df[col].fillna(df[col].mode()[0], inplace=True)

    # ── 5. Timestamps ─────────────────────────────────────────
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.sort_values(["farm_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    out = PROCESSED / "crop_data_clean.csv"
    df.to_csv(out, index=False)
    logger.success(f"  Cleaned crop data → {out}  shape={df.shape}")
    return df


def clean_weather_data(path: Path | None = None) -> pd.DataFrame:
    """
    Load raw weather_timeseries.csv, apply forward-fill for time-series gaps.

    Steps:
      1. Parse dates
      2. Sort by farm_id, date
      3. Forward-fill then backward-fill missing values (per farm group)
      4. Drop remaining NaNs (edge rows)
    """
    src = path or (RAW_DIR / "weather_timeseries.csv")
    if not src.exists():
        raise FileNotFoundError(
            f"Weather data not found: {src}\n"
            "Run: python -m src.data_ingestion.sensor_simulator"
        )

    logger.info(f"Loading weather data from {src} …")
    df = pd.read_csv(src, parse_dates=["date"])
    df.sort_values(["farm_id", "date"], inplace=True)

    weather_cols = ["t_min", "t_max", "t_mean", "humidity",
                    "rainfall", "solar_rad", "wind_speed", "gdd"]

    # Introduce ~2 % synthetic missing to demonstrate forward-fill
    rng = np.random.default_rng(42)
    mask = rng.random(df[weather_cols].shape) < 0.02
    df_copy = df.copy()
    df_copy[weather_cols] = df_copy[weather_cols].where(~mask, np.nan)

    # Forward-fill then backward-fill within each farm
    df_copy[weather_cols] = (
        df_copy.groupby("farm_id")[weather_cols]
        .transform(lambda g: g.ffill().bfill())
    )

    n_remaining = df_copy[weather_cols].isnull().sum().sum()
    if n_remaining:
        logger.warning(f"  {n_remaining} NaNs remain after ffill/bfill – dropping rows.")
        df_copy.dropna(subset=weather_cols, inplace=True)

    df_copy.reset_index(drop=True, inplace=True)
    out = PROCESSED / "weather_clean.csv"
    df_copy.to_csv(out, index=False)
    logger.success(f"  Cleaned weather data → {out}  shape={df_copy.shape}")
    return df_copy


if __name__ == "__main__":
    clean_crop_data()
    clean_weather_data()
