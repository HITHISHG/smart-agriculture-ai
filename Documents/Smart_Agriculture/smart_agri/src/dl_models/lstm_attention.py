"""
src/dl_models/lstm_attention.py
────────────────────────────────────────────────────────────────
Phase 2 – LSTM + Multi-Head Attention for Yield Prediction

Architecture:
  Input (batch, seq_len=90, n_features)
    → Bidirectional LSTM  (hidden=128, layers=2, dropout=0.3)
    → Multi-Head Attention (heads=4, embed=256)
    → LayerNorm
    → Dense (128 → 64) with Residual + BatchNorm
    → Output (1)

Training:
  • ReduceLROnPlateau scheduling
  • EarlyStopping (patience=10)
  • Gradient clipping (max_norm=1.0)
  • Checkpoint saved to models/checkpoints/lstm_best.pt

Run:
    python -m src.dl_models.lstm_attention
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from torch.optim.lr_scheduler import ReduceLROnPlateau
from loguru import logger
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT     = Path(__file__).resolve().parents[2]
CKPT_DIR = ROOT / "models" / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Hyper-parameters ──────────────────────────────────────────
SEQ_LEN    = 90       # days of history
HIDDEN     = 128
NUM_LAYERS = 2
N_HEADS    = 4
EMBED_DIM  = 256      # LSTM output: 2 * HIDDEN
DROPOUT    = 0.3
BATCH_SIZE = 64
EPOCHS     = 100
LR         = 1e-3
PATIENCE   = 10

WEATHER_FEATURES = ["t_min", "t_max", "t_mean", "humidity",
                    "rainfall", "solar_rad", "wind_speed", "gdd"]


# ── Dataset ───────────────────────────────────────────────────

class WeatherSequenceDataset(Dataset):
    """
    Sliding-window dataset over per-farm weather sequences.
    X shape: (seq_len, n_features)
    y shape: scalar (mean yield in that window from crop_data)
    """

    def __init__(
        self,
        weather_df: pd.DataFrame,
        crop_df:    pd.DataFrame,
        seq_len:    int = SEQ_LEN,
        scaler:     Optional[RobustScaler] = None,
        fit_scaler: bool = True,
    ) -> None:
        self.seq_len = seq_len
        self.samples: list[tuple[np.ndarray, float]] = []

        weather_df = weather_df.sort_values(["farm_id", "date"])
        crop_df    = crop_df.copy()
        if "timestamp" in crop_df.columns:
            crop_df["date"] = pd.to_datetime(crop_df["timestamp"]).dt.date
        crop_df["date"] = pd.to_datetime(crop_df["date"])

        # Scaler
        if scaler is None:
            scaler = RobustScaler()
        if fit_scaler:
            scaler.fit(weather_df[WEATHER_FEATURES])
        self.scaler = scaler

        for farm_id, farm_wx in weather_df.groupby("farm_id"):
            farm_wx = farm_wx.reset_index(drop=True)
            feat_arr = scaler.transform(farm_wx[WEATHER_FEATURES].values).astype(np.float32)

            farm_crop = crop_df[crop_df["farm_id"] == farm_id]

            for i in range(seq_len, len(farm_wx)):
                window   = feat_arr[i - seq_len : i]        # (seq_len, n_feat)
                end_date = farm_wx.iloc[i]["date"]

                # target: mean yield of readings within the window period
                start_date = farm_wx.iloc[i - seq_len]["date"]
                mask = (
                    (farm_crop["date"] >= start_date) &
                    (farm_crop["date"] <= end_date)
                )
                if mask.sum() == 0:
                    continue
                y_val = float(farm_crop.loc[mask, "yield_kg_per_ha"].mean())
                self.samples.append((window, y_val))

        if not self.samples:
            raise RuntimeError(
                "No samples built. Ensure weather and crop data overlap in date ranges."
            )
        logger.info(f"WeatherSequenceDataset: {len(self.samples)} samples")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.samples[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


# ── Model ─────────────────────────────────────────────────────

class LSTMWithAttention(nn.Module):
    """
    Bidirectional LSTM → Multi-Head Attention → Residual Dense → Yield.

    No vanishing gradients: LayerNorm on attention output,
    BatchNorm + Residual skip in dense layers.
    """

    def __init__(
        self,
        n_features:  int = len(WEATHER_FEATURES),
        hidden:      int = HIDDEN,
        num_layers:  int = NUM_LAYERS,
        n_heads:     int = N_HEADS,
        dropout:     float = DROPOUT,
    ) -> None:
        super().__init__()
        self.hidden    = hidden
        self.n_heads   = n_heads
        lstm_out_dim   = hidden * 2  # bidirectional

        # ── LSTM ─────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size   = n_features,
            hidden_size  = hidden,
            num_layers   = num_layers,
            batch_first  = True,
            dropout      = dropout if num_layers > 1 else 0.0,
            bidirectional= True,
        )

        # ── Multi-Head Attention ─────────────────────────────
        self.attention  = nn.MultiheadAttention(
            embed_dim   = lstm_out_dim,
            num_heads   = n_heads,
            dropout     = dropout,
            batch_first = True,
        )
        self.attn_norm  = nn.LayerNorm(lstm_out_dim)

        # ── Dense layers with Residual + BatchNorm ────────────
        # Project lstm_out_dim → 128 → 64 → 1
        self.proj        = nn.Linear(lstm_out_dim, 128)
        self.bn1         = nn.BatchNorm1d(128)
        self.fc1         = nn.Linear(128, 128)
        self.bn2         = nn.BatchNorm1d(128)
        self.fc2         = nn.Linear(128, 64)
        self.bn3         = nn.BatchNorm1d(64)
        self.out         = nn.Linear(64, 1)
        self.dropout     = nn.Dropout(dropout)
        self.act         = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        lstm_out, _ = self.lstm(x)              # (batch, seq_len, hidden*2)

        # Attention over all time steps
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attn_out     = self.attn_norm(lstm_out + attn_out)  # residual

        # Take the last time step representation
        ctx = attn_out[:, -1, :]                # (batch, hidden*2)

        # Dense with residual
        h = self.act(self.bn1(self.proj(ctx)))           # (batch, 128)
        h = self.dropout(h)
        h = self.act(self.bn2(self.fc1(h))) + h          # residual
        h = self.dropout(h)
        h = self.act(self.bn3(self.fc2(h)))              # (batch, 64)
        return self.out(h).squeeze(-1)                   # (batch,)


# ── Training utilities ────────────────────────────────────────

def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_epoch(
    model:     LSTMWithAttention,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> float:
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        preds = model(X_batch)
        loss  = criterion(preds, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def eval_epoch(
    model:     LSTMWithAttention,
    loader:    DataLoader,
    criterion: nn.Module,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds, all_true = [], []
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        preds  = model(X_batch)
        loss   = criterion(preds, y_batch)
        total_loss += loss.item() * len(y_batch)
        all_preds.append(preds.cpu().numpy())
        all_true.append(y_batch.cpu().numpy())
    preds_arr = np.concatenate(all_preds)
    true_arr  = np.concatenate(all_true)
    return total_loss / len(loader.dataset), preds_arr, true_arr


# ── Main training function ────────────────────────────────────

def train_lstm(
    weather_path: Path | None = None,
    crop_path:    Path | None = None,
    epochs:       int   = EPOCHS,
    batch_size:   int   = BATCH_SIZE,
    lr:           float = LR,
    patience:     int   = PATIENCE,
    seq_len:      int   = SEQ_LEN,
    save_path:    Path | None = None,
) -> dict:
    """
    Full training pipeline. Returns metrics dict.
    """
    weather_path = weather_path or (ROOT / "data" / "processed" / "weather_clean.csv")
    crop_path    = crop_path    or (ROOT / "data" / "processed" / "crop_data_clean.csv")
    save_path    = save_path    or (CKPT_DIR / "lstm_best.pt")

    if not weather_path.exists():
        from src.preprocessing.cleaner import clean_weather_data
        clean_weather_data()
    if not crop_path.exists():
        from src.preprocessing.cleaner import clean_crop_data
        clean_crop_data()

    logger.info("Loading weather + crop data …")
    weather_df = pd.read_csv(weather_path, parse_dates=["date"])
    crop_df    = pd.read_csv(crop_path)

    # ── Dataset & splits ──────────────────────────────────────
    full_ds  = WeatherSequenceDataset(weather_df, crop_df, seq_len=seq_len)
    n        = len(full_ds)
    n_test   = int(n * 0.15)
    n_val    = int(n * 0.10)
    n_train  = n - n_test - n_val
    train_ds, val_ds, test_ds = random_split(
        full_ds, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=0)

    n_feat = len(WEATHER_FEATURES)
    model  = LSTMWithAttention(n_features=n_feat).to(DEVICE)
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer  = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion  = nn.HuberLoss(delta=1.0)
    scheduler  = ReduceLROnPlateau(optimizer, patience=5, factor=0.5, verbose=False)

    best_val_loss = float("inf")
    no_improve    = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "val_rmse": []}

    for epoch in range(1, epochs + 1):
        train_loss             = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, v_preds, v_true = eval_epoch(model, val_loader, criterion)
        val_rmse               = _rmse(v_true, v_preds)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_rmse"].append(val_rmse)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:03d}/{epochs} | "
                f"train={train_loss:.4f} | val={val_loss:.4f} | "
                f"val_RMSE={val_rmse:.2f} | lr={optimizer.param_groups[0]['lr']:.6f}"
            )

        if no_improve >= patience:
            logger.info(f"Early stopping at epoch {epoch}.")
            break

    # ── Final test evaluation ─────────────────────────────────
    model.load_state_dict(torch.load(save_path, map_location=DEVICE))
    _, t_preds, t_true = eval_epoch(model, test_loader, criterion)

    metrics = {
        "test_r2":   round(float(r2_score(t_true, t_preds)), 4),
        "test_rmse": round(_rmse(t_true, t_preds), 2),
        "test_mae":  round(float(mean_absolute_error(t_true, t_preds)), 2),
        "best_val_loss": round(best_val_loss, 6),
        "epochs_trained": epoch,
        "model_path": str(save_path),
    }
    logger.success(
        f"LSTM Test → R²={metrics['test_r2']} | RMSE={metrics['test_rmse']} | "
        f"MAE={metrics['test_mae']}"
    )
    logger.success(f"Model saved → {save_path}")
    return {"metrics": metrics, "history": history, "model": model,
            "scaler": full_ds.scaler}


# ── Inference ─────────────────────────────────────────────────

def predict_lstm(
    sequence: np.ndarray,          # shape (seq_len, n_features) unscaled
    scaler: RobustScaler | None = None,
    model:  LSTMWithAttention | None = None,
    model_path: Path | None = None,
) -> float:
    """
    Predict yield from a single weather sequence.
    sequence: numpy array (90, len(WEATHER_FEATURES)) – raw values
    """
    if model is None:
        p = model_path or (CKPT_DIR / "lstm_best.pt")
        model = LSTMWithAttention(n_features=len(WEATHER_FEATURES)).to(DEVICE)
        model.load_state_dict(torch.load(p, map_location=DEVICE))
    model.eval()

    if scaler is not None:
        sequence = scaler.transform(sequence)

    x = torch.from_numpy(sequence.astype(np.float32)).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred = model(x).item()
    return float(pred)


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    result = train_lstm()
    logger.success(f"Training complete: {result['metrics']}")
