"""
src/ml_models/predict_ml.py
────────────────────────────────────────────────────────────────
Inference module for the trained ML models.

Provides:
  • predict_single(features_dict) → predicted yield + SHAP values
  • predict_batch(df) → DataFrame with predictions
  • generate_shap_report(model, X, feature_names) → dict + matplotlib figure
  • load_best_model() → sklearn estimator

Used by:
  • FastAPI  /predict_ml  endpoint
  • Streamlit ML prediction tab
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

ROOT     = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "models" / "checkpoints"

# Feature order must match preprocessor output
from src.preprocessing.feature_engineer import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    add_engineered_features, load_pipeline,
)


# ── Model & preprocessor loading ─────────────────────────────

def load_best_model(path: Path | None = None):
    """Load the best ML model checkpoint."""
    p = path or (CKPT_DIR / "best_ml_model.pkl")
    if not p.exists():
        raise FileNotFoundError(f"Model not found: {p}\nRun: python -m src.ml_models.train_ml")
    with open(p, "rb") as f:
        model = pickle.load(f)
    logger.info(f"Loaded ML model: {type(model).__name__} from {p}")
    return model


def load_model_by_name(name: str):
    """Load a specific model by name: rf | xgb | lgbm | best."""
    mapping = {
        "rf":   "rf_best.pkl",
        "xgb":  "xgb_best.pkl",
        "lgbm": "lgbm_best.pkl",
        "best": "best_ml_model.pkl",
    }
    fname = mapping.get(name.lower(), "best_ml_model.pkl")
    return load_best_model(CKPT_DIR / fname)


# ── Feature preparation helper ────────────────────────────────

_PREPROCESSOR_CACHE: dict = {}


def _get_preprocessor():
    if "pipe" not in _PREPROCESSOR_CACHE:
        _PREPROCESSOR_CACHE["pipe"] = load_pipeline(CKPT_DIR / "preprocessor.pkl")
    return _PREPROCESSOR_CACHE["pipe"]


def _prepare_single_row(features: dict[str, Any]) -> np.ndarray:
    """
    Convert a flat feature dict to a preprocessed 2-D array ready for model.predict().
    Handles missing engineered features by computing them where possible.
    """
    df = pd.DataFrame([features])

    # Ensure timestamp column for rolling features
    if "timestamp" not in df.columns:
        df["timestamp"] = pd.Timestamp("2024-01-01")
    if "farm_id" not in df.columns:
        df["farm_id"] = 0

    # Derive engineered features
    df = add_engineered_features(df)

    preprocessor = _get_preprocessor()
    avail_num = [c for c in NUMERIC_FEATURES     if c in df.columns]
    avail_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    X = df[avail_num + avail_cat]
    return preprocessor.transform(X)


# ── Prediction functions ──────────────────────────────────────

def predict_single(
    features: dict[str, Any],
    model_name: str = "best",
) -> dict[str, Any]:
    """
    Predict crop yield for a single input.

    Args:
        features:   dict with sensor + agronomic readings
        model_name: 'rf' | 'xgb' | 'lgbm' | 'best'

    Returns:
        {
          "predicted_yield": float,
          "model": str,
          "shap_top5": {feature: shap_value, ...},
          "confidence_interval": [low, high]  # RF tree variance estimate
        }
    """
    model = load_model_by_name(model_name)
    X     = _prepare_single_row(features)
    pred  = float(model.predict(X)[0])

    # ── SHAP values ───────────────────────────────────────────
    shap_top5: dict[str, float] = {}
    try:
        explainer    = shap.TreeExplainer(model)
        shap_values  = explainer.shap_values(X)
        feature_names = list(_get_preprocessor().get_feature_names_out())
        shap_dict    = dict(zip(feature_names, shap_values[0].tolist()))
        sorted_shap  = sorted(shap_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        shap_top5    = dict(sorted_shap[:5])
    except Exception as e:
        logger.warning(f"SHAP computation skipped: {e}")

    # ── Confidence interval (RF only) ─────────────────────────
    ci_low, ci_high = pred * 0.9, pred * 1.1
    model_class = type(model).__name__
    if model_class == "RandomForestRegressor":
        tree_preds = np.array([tree.predict(X)[0] for tree in model.estimators_])
        ci_low  = float(np.percentile(tree_preds, 5))
        ci_high = float(np.percentile(tree_preds, 95))

    return {
        "predicted_yield":    round(pred, 2),
        "model":              model_class,
        "shap_top5":          shap_top5,
        "confidence_interval":[round(ci_low, 2), round(ci_high, 2)],
    }


def predict_batch(
    df: pd.DataFrame,
    model_name: str = "best",
) -> pd.DataFrame:
    """
    Predict for a DataFrame of inputs.
    Appends 'predicted_yield' column.
    """
    model        = load_model_by_name(model_name)
    preprocessor = _get_preprocessor()

    df_feat = add_engineered_features(df.copy())
    avail_num = [c for c in NUMERIC_FEATURES     if c in df_feat.columns]
    avail_cat = [c for c in CATEGORICAL_FEATURES if c in df_feat.columns]
    X = df_feat[avail_num + avail_cat]
    X_t = preprocessor.transform(X)

    df_feat["predicted_yield"] = model.predict(X_t)
    return df_feat


# ── SHAP report ───────────────────────────────────────────────

def generate_shap_report(
    model=None,
    X: np.ndarray | None = None,
    feature_names: list[str] | None = None,
    max_display: int = 15,
    save_path: Path | None = None,
) -> tuple[dict, plt.Figure]:
    """
    Generate SHAP summary plot and importance dict.

    Returns:
        importance_dict: {feature: mean_abs_shap}
        fig: matplotlib Figure
    """
    if model is None:
        model = load_best_model()

    if X is None:
        # Use a sample of the test set
        from src.preprocessing.feature_engineer import prepare_features
        result = prepare_features()
        X = result[2]  # X_test
        feature_names = result[7]

    preprocessor = _get_preprocessor()
    if feature_names is None:
        feature_names = list(preprocessor.get_feature_names_out())

    logger.info("Computing SHAP values …")
    try:
        explainer   = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception:
        # Fallback: KernelExplainer on small sample
        bg = shap.sample(X, min(50, len(X)))
        explainer   = shap.KernelExplainer(model.predict, bg)
        shap_values = explainer.shap_values(X[:200])
        X           = X[:200]

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance_dict = {
        fn: float(v)
        for fn, v in sorted(
            zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True
        )
    }

    # ── Plot ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X,
        feature_names=feature_names,
        max_display=max_display,
        show=False, plot_type="bar",
    )
    plt.title("SHAP Feature Importance – Crop Yield Prediction", fontsize=13)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.success(f"SHAP plot saved → {save_path}")

    return importance_dict, fig


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    sample = {
        "farm_id": 1,
        "crop_type": "Rice",
        "soil_type": "Loamy",
        "temperature": 29.5,
        "humidity": 72.0,
        "rainfall": 6.5,
        "soil_pH": 6.4,
        "soil_N": 150.0,
        "soil_P": 32.0,
        "soil_K": 210.0,
        "growing_degree_days": 18.0,
        "drought_stress_index": 0.15,
        "pest_pressure": 0.08,
        "nutrient_score": 0.72,
    }
    result = predict_single(sample)
    logger.info(f"Predicted yield: {result['predicted_yield']} kg/ha")
    logger.info(f"Top SHAP features: {result['shap_top5']}")
    logger.info(f"90% CI: {result['confidence_interval']}")
