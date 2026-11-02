"""
src/ml_models/train_ml.py
────────────────────────────────────────────────────────────────
Phase 1 – ML Baseline Training

Models:
  • Random Forest (sklearn)
  • XGBoost
  • LightGBM

Tuning:
  • Optuna with 50 trials per model
  • 5-fold cross-validation on RMSE

Artefacts saved to models/checkpoints/:
  • rf_best.pkl, xgb_best.pkl, lgbm_best.pkl
  • best_ml_model.pkl  (winner across all three)
  • training_results.json

Run:
    python -m src.ml_models.train_ml
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

# ── Optional heavy deps (need libomp on macOS) ─────────────────
try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    xgb = None          # type: ignore
    _HAS_XGB = False
    logger.warning("XGBoost unavailable (libomp missing). Using HistGradientBoosting as fallback.")

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None          # type: ignore
    _HAS_LGB = False
    logger.warning("LightGBM unavailable (libomp missing). Using HistGradientBoosting as fallback.")

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT       = Path(__file__).resolve().parents[2]
CKPT_DIR   = ROOT / "models" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

N_TRIALS   = 50
CV_FOLDS   = 5
SEED       = 42


# ── Data loading ──────────────────────────────────────────────

def load_data() -> tuple[np.ndarray, np.ndarray, np.ndarray,
                          np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run or load preprocessing pipeline and return splits."""
    from src.preprocessing.feature_engineer import prepare_features, load_pipeline, save_pipeline
    from pathlib import Path

    pkl = CKPT_DIR / "preprocessor.pkl"
    if pkl.exists():
        # Re-use existing preprocessor to avoid data leakage
        transformer = load_pipeline(pkl)
        from src.preprocessing.cleaner import clean_crop_data
        from src.preprocessing.feature_engineer import (
            add_engineered_features, NUMERIC_FEATURES,
            CATEGORICAL_FEATURES, TARGET,
        )
        from sklearn.model_selection import train_test_split

        df_path = ROOT / "data" / "processed" / "crop_data_clean.csv"
        if not df_path.exists():
            df = clean_crop_data()
        else:
            df = pd.read_csv(df_path, parse_dates=["timestamp"])
        df = add_engineered_features(df)
        df.dropna(subset=[TARGET], inplace=True)

        avail_num = [c for c in NUMERIC_FEATURES     if c in df.columns]
        avail_cat = [c for c in CATEGORICAL_FEATURES if c in df.columns]
        X = df[avail_num + avail_cat]
        y = df[TARGET].values.astype(np.float32)
        strat = df["crop_type"]

        X_tv, X_test, y_tv, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=strat)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv, test_size=0.125, random_state=SEED,
            stratify=X_tv["crop_type"])

        X_train_t = transformer.transform(X_train)
        X_val_t   = transformer.transform(X_val)
        X_test_t  = transformer.transform(X_test)
        feature_names = list(transformer.get_feature_names_out())
    else:
        result = prepare_features()
        (X_train_t, X_val_t, X_test_t,
         y_train, y_val, y_test, transformer, feature_names) = result
        save_pipeline(transformer, pkl)

    return X_train_t, X_val_t, X_test_t, y_train, y_val, y_test, feature_names


# ── Objective functions ───────────────────────────────────────

def _rf_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    params = {
        "n_estimators":      trial.suggest_int("n_estimators", 100, 600, step=50),
        "max_depth":         trial.suggest_int("max_depth", 5, 30),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
        "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        "random_state":      SEED,
        "n_jobs":            -1,
    }
    model = RandomForestRegressor(**params)
    kf    = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


def _xgb_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    if _HAS_XGB:
        params = {
            "n_estimators":   trial.suggest_int("n_estimators", 100, 800, step=50),
            "max_depth":      trial.suggest_int("max_depth", 3, 12),
            "learning_rate":  trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":      trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":      trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":     trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "random_state": SEED, "n_jobs": -1, "verbosity": 0,
        }
        model = xgb.XGBRegressor(**params)
    else:
        # HistGradientBoosting fallback (pure Python, no libomp needed)
        params = {
            "max_iter":       trial.suggest_int("max_iter", 100, 500, step=50),
            "max_depth":      trial.suggest_int("max_depth", 3, 12),
            "learning_rate":  trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 50),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
            "random_state": SEED,
        }
        model = HistGradientBoostingRegressor(**params)
    kf     = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


def _lgbm_objective(trial: optuna.Trial, X: np.ndarray, y: np.ndarray) -> float:
    if _HAS_LGB:
        params = {
            "n_estimators":    trial.suggest_int("n_estimators", 100, 800, step=50),
            "num_leaves":      trial.suggest_int("num_leaves", 20, 150),
            "max_depth":       trial.suggest_int("max_depth", 3, 15),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample":       trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "random_state": SEED, "n_jobs": -1, "verbosity": -1,
        }
        model = lgb.LGBMRegressor(**params)
    else:
        # HistGradientBoosting fallback
        params = {
            "max_iter":          trial.suggest_int("max_iter", 100, 500, step=50),
            "max_depth":         trial.suggest_int("max_depth", 3, 12),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 5, 50),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-6, 10.0, log=True),
            "random_state": SEED,
        }
        model = HistGradientBoostingRegressor(**params)
    kf     = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = cross_val_score(model, X, y, cv=kf, scoring="neg_root_mean_squared_error")
    return float(-scores.mean())


# ── Train & evaluate ──────────────────────────────────────────

def _evaluate(model: Any, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, float]:
    preds = model.predict(X_test)
    rmse  = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae   = float(mean_absolute_error(y_test, preds))
    r2    = float(r2_score(y_test, preds))
    return {"rmse": rmse, "mae": mae, "r2": r2}


def tune_and_train(
    X_train: np.ndarray,
    X_val:   np.ndarray,
    X_test:  np.ndarray,
    y_train: np.ndarray,
    y_val:   np.ndarray,
    y_test:  np.ndarray,
    n_trials: int = N_TRIALS,
) -> dict[str, Any]:
    """
    Tune RF / XGB / LightGBM, retrain on train+val with best params,
    evaluate on test set.
    Returns dict with models, metrics, best model name.
    """
    X_full = np.vstack([X_train, X_val])
    y_full = np.concatenate([y_train, y_val])

    _xgb_class  = xgb.XGBRegressor if _HAS_XGB else HistGradientBoostingRegressor
    _lgbm_class = lgb.LGBMRegressor if _HAS_LGB else HistGradientBoostingRegressor
    _xgb_label  = "XGBoost"  if _HAS_XGB else "XGBoost(HGB-fallback)"
    _lgbm_label = "LightGBM" if _HAS_LGB else "LightGBM(HGB-fallback)"

    configs = [
        ("RandomForest", _rf_objective,   RandomForestRegressor, "rf_best.pkl"),
        (_xgb_label,     _xgb_objective,  _xgb_class,            "xgb_best.pkl"),
        (_lgbm_label,    _lgbm_objective, _lgbm_class,           "lgbm_best.pkl"),
    ]

    results: dict[str, Any]   = {}
    best_rmse = float("inf")
    best_name = ""

    for model_name, objective, ModelClass, fname in configs:
        logger.info(f"Tuning {model_name} ({n_trials} trials) …")

        study = optuna.create_study(
            direction="minimize",
            study_name=f"study_{model_name}",
            sampler=optuna.samplers.TPESampler(seed=SEED),
        )
        study.optimize(
            lambda trial, obj=objective: obj(trial, X_train, y_train),
            n_trials=n_trials,
            show_progress_bar=False,
        )

        best_params = study.best_params
        logger.info(f"  Best RMSE (CV): {study.best_value:.4f}")
        logger.info(f"  Best params: {best_params}")

        # Retrain on full train+val
        best_params = dict(best_params)  # make a mutable copy
        if model_name in ("RandomForest",) or "fallback" not in model_name:
            best_params.setdefault("random_state", SEED)
        if "XGBoost" in model_name and _HAS_XGB:
            best_params["verbosity"] = 0
            best_params["n_jobs"]    = -1
        elif "LightGBM" in model_name and _HAS_LGB:
            best_params["verbosity"] = -1
            best_params["n_jobs"]    = -1
        elif "HGB" in model_name or ModelClass is HistGradientBoostingRegressor:
            best_params.setdefault("random_state", SEED)

        model = ModelClass(**best_params)
        model.fit(X_full, y_full)

        metrics = _evaluate(model, X_test, y_test)
        logger.success(
            f"  {model_name}  R²={metrics['r2']:.4f}  "
            f"RMSE={metrics['rmse']:.2f}  MAE={metrics['mae']:.2f}"
        )

        # Save
        pkl_path = CKPT_DIR / fname
        with open(pkl_path, "wb") as f:
            pickle.dump(model, f)

        results[model_name] = {
            "model":       model,
            "metrics":     metrics,
            "best_params": best_params,
            "cv_rmse":     study.best_value,
            "pkl_path":    str(pkl_path),
        }

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = model_name

    # ── Save best model ───────────────────────────────────────
    best_model = results[best_name]["model"]
    best_path  = CKPT_DIR / "best_ml_model.pkl"
    with open(best_path, "wb") as f:
        pickle.dump(best_model, f)
    logger.success(f"Best model: {best_name}  RMSE={best_rmse:.2f} → {best_path}")

    # ── Persist training results ──────────────────────────────
    report = {
        name: {
            "metrics":     v["metrics"],
            "best_params": {k: float(vv) if isinstance(vv, (np.floating, np.integer)) else vv
                            for k, vv in v["best_params"].items()},
            "cv_rmse":     v["cv_rmse"],
            "pkl_path":    v["pkl_path"],
        }
        for name, v in results.items()
    }
    report["best_model"] = best_name
    with open(CKPT_DIR / "training_results.json", "w") as f:
        json.dump(report, f, indent=2)

    results["best_model_name"] = best_name
    results["best_model_path"] = str(best_path)
    return results


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info("Phase 1 – ML Baseline Training")
    logger.info("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_data()
    logger.info(f"Features: {len(feature_names)}")

    results = tune_and_train(X_train, X_val, X_test, y_train, y_val, y_test)

    logger.success("\n── Final Leaderboard ──")
    for name in list(results.keys()):
        if name in ("best_model_name", "best_model_path"):
            continue
        m = results[name]["metrics"]
        logger.success(f"  {name:<30} R²={m['r2']:.4f}  RMSE={m['rmse']:.2f}  MAE={m['mae']:.2f}")
    logger.success(f"\nBest model: {results['best_model_name']}")


if __name__ == "__main__":
    main()
