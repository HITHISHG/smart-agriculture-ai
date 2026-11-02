"""
src/generative/data_augmenter.py
────────────────────────────────────────────────────────────────
Phase 4 – Augment LSTM training data with GAN-generated synthetic
           weather sequences and demonstrate RMSE improvement.

Pipeline:
  1. Load real weather sequences (WeatherSequenceDataset)
  2. Generate N synthetic sequences using the trained GAN
  3. Merge with real data
  4. Retrain LSTM on augmented dataset
  5. Compare RMSE: baseline vs augmented

Run:
    python -m src.generative.data_augmenter
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from loguru import logger

ROOT      = Path(__file__).resolve().parents[2]
CKPT_DIR  = ROOT / "models" / "checkpoints"
SYNTH_DIR = ROOT / "data" / "synthetic"

WEATHER_FEATURES = ["t_min", "t_max", "t_mean", "humidity",
                    "rainfall", "solar_rad", "wind_speed", "gdd"]
SEQ_LEN = 90


def load_gan_models() -> tuple | None:
    """Load GAN generator and associated scaler if checkpoints exist."""
    gen_path = CKPT_DIR / "gan_generator.pt"
    if not gen_path.exists():
        logger.warning(f"GAN checkpoint not found: {gen_path}")
        return None
    try:
        import pickle
        from src.generative.gan_synthetic import (
            Generator, LATENT_DIM, CROP_TYPES, SOIL_TYPES,
            FEATURE_COLS,
        )
        from sklearn.preprocessing import LabelEncoder

        # Rebuild dimension info
        cond_dim  = len(CROP_TYPES) + len(SOIL_TYPES)
        feat_dim  = len(FEATURE_COLS)
        G = Generator(LATENT_DIM, cond_dim, feat_dim)
        G.load_state_dict(torch.load(gen_path, map_location="cpu"))
        G.eval()
        return G
    except Exception as exc:
        logger.warning(f"Could not load GAN: {exc}")
        return None


def generate_synthetic_weather_sequences(
    n_sequences:  int = 500,
    seq_len:      int = SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic (sequence, yield) pairs.
    Falls back to bootstrapped perturbation if GAN unavailable.
    Returns:
        X_synth: (n_sequences, seq_len, n_features)
        y_synth: (n_sequences,)
    """
    # Try using the trained GAN
    G = load_gan_models()

    # Load real data as template
    wx_path = ROOT / "data" / "processed" / "weather_clean.csv"
    cr_path = ROOT / "data" / "processed" / "crop_data_clean.csv"

    if not wx_path.exists():
        from src.preprocessing.cleaner import clean_weather_data, clean_crop_data
        clean_weather_data()
        clean_crop_data()

    weather_df = pd.read_csv(wx_path, parse_dates=["date"])
    crop_df    = pd.read_csv(cr_path)

    # Build real sequences pool for perturbation fallback
    from src.dl_models.lstm_attention import WeatherSequenceDataset
    try:
        real_ds = WeatherSequenceDataset(weather_df, crop_df, seq_len=seq_len)
        real_seqs = np.array([real_ds[i][0].numpy() for i in range(len(real_ds))])
        real_ys   = np.array([real_ds[i][1].item()  for i in range(len(real_ds))])
    except Exception as exc:
        logger.warning(f"Could not build real dataset: {exc}")
        real_seqs = None
        real_ys   = None

    if G is not None and real_seqs is not None:
        logger.info(f"Generating {n_sequences} synthetic sequences using GAN …")
        from src.generative.gan_synthetic import (
            LATENT_DIM, CROP_TYPES, SOIL_TYPES, FEATURE_COLS,
        )
        import torch
        from sklearn.preprocessing import StandardScaler, LabelEncoder

        # We only need weather features (first 8) from GAN output
        n_weather_feats = len(WEATHER_FEATURES)
        DEVICE = torch.device("cpu")

        cond_pool = []
        for crop in CROP_TYPES:
            for soil in SOIL_TYPES:
                le_c = LabelEncoder().fit(CROP_TYPES)
                le_s = LabelEncoder().fit(SOIL_TYPES)
                crop_ohe = np.eye(len(CROP_TYPES))[le_c.transform([crop])[0]]
                soil_ohe = np.eye(len(SOIL_TYPES))[le_s.transform([soil])[0]]
                cond_pool.append(np.hstack([crop_ohe, soil_ohe]))

        rng = np.random.default_rng(42)
        X_synth = np.zeros((n_sequences, seq_len, n_weather_feats), dtype=np.float32)
        y_synth = np.zeros(n_sequences, dtype=np.float32)

        scaler = real_ds.scaler
        for i in range(n_sequences):
            cond = cond_pool[rng.integers(0, len(cond_pool))]
            cond_t = torch.from_numpy(cond.astype(np.float32)).unsqueeze(0)
            z = torch.randn(1, LATENT_DIM)
            with torch.no_grad():
                fake = G(z, cond_t).numpy()[0]
            # fake has len(FEATURE_COLS) dims; use first n_weather_feats as proxy
            fake_weather = fake[:n_weather_feats]
            fake_weather_scaled = scaler.transform([fake_weather] * seq_len)
            X_synth[i] = fake_weather_scaled
            y_synth[i] = max(0.0, fake[-1])  # last dim = yield_kg_per_ha

        logger.success(f"Generated {n_sequences} GAN sequences.")

    elif real_seqs is not None:
        logger.info(f"GAN unavailable – bootstrapping {n_sequences} synthetic sequences …")
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(real_seqs), n_sequences)
        noise = rng.normal(0, 0.05, real_seqs[idx].shape)
        X_synth = (real_seqs[idx] + noise).astype(np.float32)
        y_synth = (real_ys[idx] * rng.uniform(0.9, 1.1, len(idx))).astype(np.float32)
    else:
        logger.warning("No data available. Returning empty arrays.")
        X_synth = np.zeros((n_sequences, seq_len, len(WEATHER_FEATURES)), dtype=np.float32)
        y_synth = np.zeros(n_sequences, dtype=np.float32)

    return X_synth, y_synth


def augment_and_retrain(
    n_synthetic: int = 500,
) -> dict:
    """
    1. Train LSTM on real data only → baseline RMSE
    2. Augment with synthetic sequences → augmented RMSE
    3. Report RMSE improvement
    """
    logger.info("Step 1: Training baseline LSTM (real data only) …")
    from src.dl_models.lstm_attention import train_lstm
    baseline_result = train_lstm(
        epochs=30, patience=5,
        save_path=CKPT_DIR / "lstm_baseline.pt"
    )
    baseline_rmse = baseline_result["metrics"]["test_rmse"]
    logger.info(f"Baseline RMSE: {baseline_rmse:.2f}")

    logger.info(f"Step 2: Generating {n_synthetic} synthetic sequences …")
    X_synth, y_synth = generate_synthetic_weather_sequences(n_synthetic)

    logger.info("Step 3: Augmenting dataset and retraining LSTM …")
    aug_result = _train_lstm_augmented(X_synth, y_synth)
    aug_rmse   = aug_result["test_rmse"]
    logger.info(f"Augmented RMSE: {aug_rmse:.2f}")

    improvement = (baseline_rmse - aug_rmse) / baseline_rmse * 100.0
    logger.success(
        f"RMSE improvement with synthetic augmentation: "
        f"{improvement:+.2f}%  "
        f"({baseline_rmse:.2f} → {aug_rmse:.2f})"
    )

    report = {
        "baseline_rmse":       round(baseline_rmse, 2),
        "augmented_rmse":      round(aug_rmse, 2),
        "rmse_improvement_pct":round(improvement, 2),
        "n_synthetic_samples": n_synthetic,
    }
    out = CKPT_DIR / "augmentation_report.json"
    out.write_text(json.dumps(report, indent=2))
    logger.success(f"Augmentation report → {out}")
    return report


def _train_lstm_augmented(
    X_synth: np.ndarray,
    y_synth: np.ndarray,
) -> dict:
    """
    Add synthetic data to the real DataLoader and retrain LSTM.
    Returns test metrics dict.
    """
    import torch
    from torch.utils.data import DataLoader, TensorDataset, ConcatDataset, random_split
    from src.dl_models.lstm_attention import (
        LSTMWithAttention, train_epoch, eval_epoch, WEATHER_FEATURES,
        DEVICE, BATCH_SIZE, HIDDEN, NUM_LAYERS, N_HEADS, DROPOUT,
    )
    from sklearn.metrics import mean_squared_error
    import torch.nn as nn

    # Real dataset
    wx_path = ROOT / "data" / "processed" / "weather_clean.csv"
    cr_path = ROOT / "data" / "processed" / "crop_data_clean.csv"
    weather_df = pd.read_csv(wx_path, parse_dates=["date"])
    crop_df    = pd.read_csv(cr_path)
    from src.dl_models.lstm_attention import WeatherSequenceDataset
    real_ds = WeatherSequenceDataset(weather_df, crop_df)

    # Synthetic dataset
    Xs = torch.from_numpy(X_synth)
    ys = torch.from_numpy(y_synth)
    synth_ds = TensorDataset(Xs, ys)

    combined = ConcatDataset([real_ds, synth_ds])
    n         = len(combined)
    n_test    = int(n * 0.15)
    n_val     = int(n * 0.10)
    n_train   = n - n_test - n_val
    train_ds, val_ds, test_ds = random_split(
        combined, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model     = LSTMWithAttention(n_features=len(WEATHER_FEATURES)).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.HuberLoss()

    best_val  = float("inf")
    aug_path  = CKPT_DIR / "lstm_augmented.pt"

    for epoch in range(1, 31):
        train_epoch(model, train_loader, optimizer, criterion)
        val_loss, _, _ = eval_epoch(model, val_loader, criterion)
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), aug_path)

    model.load_state_dict(torch.load(aug_path, map_location=DEVICE))
    _, t_preds, t_true = eval_epoch(model, test_loader, criterion)
    rmse = float(np.sqrt(mean_squared_error(t_true, t_preds)))
    logger.success(f"Augmented LSTM test RMSE: {rmse:.2f}")
    return {"test_rmse": rmse}


if __name__ == "__main__":
    report = augment_and_retrain(n_synthetic=500)
    logger.success(f"Final report: {json.dumps(report, indent=2)}")
