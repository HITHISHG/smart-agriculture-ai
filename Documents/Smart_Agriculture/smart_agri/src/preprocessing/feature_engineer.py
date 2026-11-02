"""
src/preprocessing/feature_engineer.py
────────────────────────────────────────────────────────────────
Full sklearn-compatible preprocessing pipeline:
  • One-hot encode  crop_type, soil_type
  • RobustScaler    on all numeric features
  • Derive extra features: gdd_cumulative, dsi_7d_avg, nutrient_ratio
  • Split into train / val / test with stratification on crop_type

Exports:
  build_pipeline()        → fitted ColumnTransformer
  prepare_features()      → X_train, X_val, X_test, y_train, y_val, y_test
  save_pipeline(pipe, p)  → pickle to models/
  load_pipeline(p)        → ColumnTransformer
"""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from loguru import logger

ROOT         = Path(__file__).resolve().parents[2]
PROCESSED    = ROOT / "data" / "processed"
MODELS_DIR   = ROOT / "models" / "checkpoints"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NUMERIC_FEATURES = [
    "temperature", "humidity", "rainfall",
    "soil_pH", "soil_N", "soil_P", "soil_K",
    "growing_degree_days", "drought_stress_index",
    "pest_pressure", "nutrient_score",
    # engineered
    "gdd_7d_avg", "dsi_7d_avg", "nutrient_ratio", "temp_humidity_idx",
]
CATEGORICAL_FEATURES = ["crop_type", "soil_type"]
TARGET = "yield_kg_per_ha"


# ── Feature engineering ───────────────────────────────────────

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Append derived agronomic features:
      gdd_7d_avg       – 7-day rolling mean of GDD (within farm group)
      dsi_7d_avg       – 7-day rolling mean of drought stress index
      nutrient_ratio   – N / (P + K + 1)  (macro-nutrient balance)
      temp_humidity_idx – temperature × humidity / 100  (heat × moisture stress)
    """
    df = df.copy()
    df.sort_values(["farm_id", "timestamp"], inplace=True)

    df["gdd_7d_avg"] = (
        df.groupby("farm_id")["growing_degree_days"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    df["dsi_7d_avg"] = (
        df.groupby("farm_id")["drought_stress_index"]
        .transform(lambda s: s.rolling(7, min_periods=1).mean())
    )
    df["nutrient_ratio"]    = df["soil_N"] / (df["soil_P"] + df["soil_K"] + 1.0)
    df["temp_humidity_idx"] = df["temperature"] * df["humidity"] / 100.0

    logger.info("Engineered features added: gdd_7d_avg, dsi_7d_avg, nutrient_ratio, temp_humidity_idx")
    return df


# ── Pipeline builder ──────────────────────────────────────────

def build_pipeline() -> ColumnTransformer:
    """
    ColumnTransformer:
      numeric  → RobustScaler
      category → OneHotEncoder (handle_unknown='ignore', sparse_output=False)
    """
    numeric_pipeline  = Pipeline([("scaler", RobustScaler())])
    category_pipeline = Pipeline([
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    # Only use features that actually exist in the dataframe
    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline,  NUMERIC_FEATURES),
            ("cat", category_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return transformer


def get_feature_names(transformer: ColumnTransformer) -> list[str]:
    """Return output feature names after fitting the ColumnTransformer."""
    return list(transformer.get_feature_names_out())


# ── Full prepare function ─────────────────────────────────────

def prepare_features(
    df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    val_size:  float = 0.1,
    random_seed: int = 42,
) -> tuple:
    """
    End-to-end feature preparation.

    Returns:
        X_train, X_val, X_test (np.ndarray)
        y_train, y_val, y_test (np.ndarray)
        transformer            (fitted ColumnTransformer)
        feature_names          (list[str])
    """
    if df is None:
        path = PROCESSED / "crop_data_clean.csv"
        if not path.exists():
            from src.preprocessing.cleaner import clean_crop_data
            df = clean_crop_data()
        else:
            df = pd.read_csv(path, parse_dates=["timestamp"])

    df = add_engineered_features(df)

    # Drop rows where target is NaN after engineering
    df.dropna(subset=[TARGET], inplace=True)

    # ── Filter to available columns ───────────────────────────
    avail_num = [c for c in NUMERIC_FEATURES     if c in df.columns]
    avail_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]

    X = df[avail_num + avail_cat]
    y = df[TARGET].values.astype(np.float32)

    # ── Stratify on crop_type ─────────────────────────────────
    strat = df["crop_type"] if "crop_type" in df.columns else None

    # train+val | test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed, stratify=strat
    )
    strat_tv = X_tv["crop_type"] if "crop_type" in X_tv.columns else None
    val_frac  = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=val_frac, random_state=random_seed, stratify=strat_tv
    )

    # ── Fit transformer on TRAIN only ────────────────────────
    # Rebuild with actual available columns
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, RobustScaler

    transformer = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("scaler", RobustScaler())]),  avail_num),
            ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore",
                                                    sparse_output=False))]), avail_cat),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    X_train_t = transformer.fit_transform(X_train)
    X_val_t   = transformer.transform(X_val)
    X_test_t  = transformer.transform(X_test)

    feature_names = list(transformer.get_feature_names_out())

    logger.info(
        f"Data split → train={len(X_train_t)}, val={len(X_val_t)}, test={len(X_test_t)} | "
        f"features={len(feature_names)}"
    )

    # Save cleaned + engineered dataset
    engineered_path = PROCESSED / "crop_data_engineered.csv"
    df.to_csv(engineered_path, index=False)
    logger.info(f"Engineered dataset saved → {engineered_path}")

    return X_train_t, X_val_t, X_test_t, y_train, y_val, y_test, transformer, feature_names


# ── Persistence ───────────────────────────────────────────────

def save_pipeline(transformer: ColumnTransformer, path: Path | None = None) -> Path:
    out = path or (MODELS_DIR / "preprocessor.pkl")
    with open(out, "wb") as f:
        pickle.dump(transformer, f)
    logger.success(f"Preprocessor saved → {out}")
    return out


def load_pipeline(path: Path | None = None) -> ColumnTransformer:
    p = path or (MODELS_DIR / "preprocessor.pkl")
    if not p.exists():
        raise FileNotFoundError(f"Preprocessor not found: {p}")
    with open(p, "rb") as f:
        return pickle.load(f)


if __name__ == "__main__":
    result = prepare_features()
    X_train, X_val, X_test, y_train, y_val, y_test, transformer, feature_names = result
    save_pipeline(transformer)
    logger.success(
        f"Feature engineering complete. "
        f"train={X_train.shape}, val={X_val.shape}, test={X_test.shape}"
    )
