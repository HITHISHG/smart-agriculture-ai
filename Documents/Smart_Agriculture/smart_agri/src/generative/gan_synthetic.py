"""
src/generative/gan_synthetic.py
────────────────────────────────────────────────────────────────
Phase 4 – Conditional WGAN-GP for Synthetic Weather + Yield Data

Architecture:
  Generator:     noise(64) + condition_emb → MLP → synthetic_sample
  Discriminator: sample + condition_emb → MLP → real/fake score
  Training:      Wasserstein loss + Gradient Penalty (WGAN-GP)
                 No mode collapse guaranteed by GP term.

Conditions: crop_type (one-hot) + soil_type (one-hot)

Evaluation:
  • Kolmogorov-Smirnov test per feature
  • Tabular FID score (via feature statistics distance)

Run:
    python -m src.generative.gan_synthetic
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch import autograd
from loguru import logger
from scipy.stats import ks_2samp
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT      = Path(__file__).resolve().parents[2]
CKPT_DIR  = ROOT / "models" / "checkpoints"
SYNTH_DIR = ROOT / "data" / "synthetic"
SYNTH_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 64
BATCH_SIZE = 64
EPOCHS     = 200
LR         = 2e-4
N_CRITIC   = 5       # WGAN-GP: train discriminator N times per generator step
GP_LAMBDA  = 10.0

FEATURE_COLS = [
    "temperature", "humidity", "rainfall", "growing_degree_days",
    "drought_stress_index", "soil_N", "soil_P", "soil_K",
    "yield_kg_per_ha",
]
CROP_TYPES = ["Rice","Wheat","Maize","Sugarcane","Cotton",
              "Soybean","Tomato","Potato","Barley","Millet"]
SOIL_TYPES = ["Sandy","Loamy","Clay","Silty","Peaty"]


# ── Model Components ──────────────────────────────────────────

def _mlp_block(in_dim: int, out_dim: int, bn: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(in_dim, out_dim)]
    if bn:
        layers.append(nn.BatchNorm1d(out_dim))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class Generator(nn.Module):
    """
    Conditional Generator.
    Input:  z (latent) + condition_vector
    Output: synthetic sample (len(FEATURE_COLS),)
    """
    def __init__(self, latent_dim: int, cond_dim: int, out_dim: int) -> None:
        super().__init__()
        in_dim = latent_dim + cond_dim
        self.net = nn.Sequential(
            _mlp_block(in_dim,  256),
            _mlp_block(256,     512),
            _mlp_block(512,     256),
            nn.Linear(256, out_dim),
            nn.Tanh(),           # output in [-1, 1], we'll inverse-scale later
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, cond], dim=1))


class Discriminator(nn.Module):
    """
    Conditional Discriminator (Critic for WGAN-GP).
    No Sigmoid – outputs unbounded score.
    No BatchNorm (breaks WGAN-GP gradient penalty).
    """
    def __init__(self, feat_dim: int, cond_dim: int) -> None:
        super().__init__()
        in_dim = feat_dim + cond_dim
        self.net = nn.Sequential(
            _mlp_block(in_dim, 256, bn=False),
            nn.Dropout(0.3),
            _mlp_block(256,    512, bn=False),
            nn.Dropout(0.3),
            _mlp_block(512,    256, bn=False),
            nn.Linear(256, 1),   # Wasserstein score
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, cond], dim=1))


# ── Gradient Penalty ──────────────────────────────────────────

def gradient_penalty(
    critic:    Discriminator,
    real:      torch.Tensor,
    fake:      torch.Tensor,
    cond:      torch.Tensor,
    lambda_gp: float = GP_LAMBDA,
) -> torch.Tensor:
    """WGAN-GP gradient penalty term."""
    batch = real.size(0)
    alpha = torch.rand(batch, 1, device=DEVICE).expand_as(real)
    interpolates = (alpha * real + (1 - alpha) * fake).requires_grad_(True)
    d_interpolates = critic(interpolates, cond)
    grads = autograd.grad(
        outputs     = d_interpolates,
        inputs      = interpolates,
        grad_outputs= torch.ones_like(d_interpolates),
        create_graph= True,
        retain_graph= True,
    )[0]
    gp = ((grads.norm(2, dim=1) - 1) ** 2).mean()
    return lambda_gp * gp


# ── Data preparation ──────────────────────────────────────────

def load_and_prepare() -> tuple[np.ndarray, np.ndarray, StandardScaler,
                                 LabelEncoder, LabelEncoder]:
    path = ROOT / "data" / "processed" / "crop_data_clean.csv"
    if not path.exists():
        from src.preprocessing.cleaner import clean_crop_data
        clean_crop_data()
    df = pd.read_csv(path)

    le_crop = LabelEncoder().fit(CROP_TYPES)
    le_soil = LabelEncoder().fit(SOIL_TYPES)

    crop_ohe = np.eye(len(CROP_TYPES))[le_crop.transform(df["crop_type"])]
    soil_ohe = np.eye(len(SOIL_TYPES))[le_soil.transform(df["soil_type"])]
    cond     = np.hstack([crop_ohe, soil_ohe]).astype(np.float32)

    feats  = df[FEATURE_COLS].values.astype(np.float32)
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats)

    return feats_scaled, cond, scaler, le_crop, le_soil


# ── Training ──────────────────────────────────────────────────

def train_wgan_gp(
    epochs:     int   = EPOCHS,
    batch_size: int   = BATCH_SIZE,
    lr:         float = LR,
    n_critic:   int   = N_CRITIC,
    latent_dim: int   = LATENT_DIM,
    save_path:  Path | None = None,
) -> dict:
    feats, cond, scaler, le_crop, le_soil = load_and_prepare()
    N        = len(feats)
    feat_dim = feats.shape[1]
    cond_dim = cond.shape[1]

    feats_t = torch.from_numpy(feats).to(DEVICE)
    cond_t  = torch.from_numpy(cond).to(DEVICE)

    G = Generator(latent_dim, cond_dim, feat_dim).to(DEVICE)
    D = Discriminator(feat_dim, cond_dim).to(DEVICE)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))

    g_losses, d_losses = [], []

    logger.info(f"Training WGAN-GP: {epochs} epochs | DEVICE={DEVICE}")

    for epoch in range(1, epochs + 1):
        # ── Critic steps ──────────────────────────────────────
        d_loss_epoch = 0.0
        for _ in range(n_critic):
            idx   = torch.randint(0, N, (batch_size,))
            real  = feats_t[idx]
            c     = cond_t[idx]
            z     = torch.randn(batch_size, latent_dim, device=DEVICE)
            fake  = G(z, c).detach()
            gp    = gradient_penalty(D, real, fake, c)
            d_loss = D(fake, c).mean() - D(real, c).mean() + gp
            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()
            d_loss_epoch += d_loss.item()

        # ── Generator step ────────────────────────────────────
        idx   = torch.randint(0, N, (batch_size,))
        c     = cond_t[idx]
        z     = torch.randn(batch_size, latent_dim, device=DEVICE)
        fake  = G(z, c)
        g_loss = -D(fake, c).mean()
        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        g_losses.append(g_loss.item())
        d_losses.append(d_loss_epoch / n_critic)

        if epoch % 50 == 0 or epoch == 1:
            logger.info(
                f"Epoch {epoch:03d}/{epochs} | "
                f"G={g_loss.item():.4f} | D={d_loss_epoch/n_critic:.4f}"
            )

    # ── Save checkpoints ──────────────────────────────────────
    sp = save_path or CKPT_DIR
    torch.save(G.state_dict(), sp / "gan_generator.pt")
    torch.save(D.state_dict(), sp / "gan_discriminator.pt")
    logger.success(f"GAN checkpoints saved → {sp}")

    return {
        "generator":   G,
        "discriminator": D,
        "scaler":      scaler,
        "le_crop":     le_crop,
        "le_soil":     le_soil,
        "g_losses":    g_losses,
        "d_losses":    d_losses,
        "feat_dim":    feat_dim,
        "cond_dim":    cond_dim,
    }


# ── Generation ────────────────────────────────────────────────

@torch.no_grad()
def generate_samples(
    n:          int,
    crop_type:  str,
    soil_type:  str,
    gan_result: dict,
) -> pd.DataFrame:
    """Generate n synthetic samples for given crop + soil type."""
    G       = gan_result["generator"].eval().to(DEVICE)
    scaler  = gan_result["scaler"]
    le_crop = gan_result["le_crop"]
    le_soil = gan_result["le_soil"]
    cond_dim = gan_result["cond_dim"]

    crop_idx = le_crop.transform([crop_type])[0]
    soil_idx = le_soil.transform([soil_type])[0]
    crop_ohe = np.eye(len(CROP_TYPES))[crop_idx]
    soil_ohe = np.eye(len(SOIL_TYPES))[soil_idx]
    cond_vec = np.hstack([crop_ohe, soil_ohe]).astype(np.float32)
    cond_t   = torch.from_numpy(
        np.tile(cond_vec, (n, 1))
    ).to(DEVICE)

    z = torch.randn(n, LATENT_DIM, device=DEVICE)
    fake_scaled = G(z, cond_t).cpu().numpy()
    fake_raw    = scaler.inverse_transform(fake_scaled)

    df = pd.DataFrame(fake_raw, columns=FEATURE_COLS)
    df["crop_type"] = crop_type
    df["soil_type"] = soil_type
    # Clip to realistic bounds
    df["yield_kg_per_ha"]     = df["yield_kg_per_ha"].clip(lower=0)
    df["drought_stress_index"]= df["drought_stress_index"].clip(0, 1)
    df["humidity"]            = df["humidity"].clip(0, 100)
    return df


# ── Evaluation ────────────────────────────────────────────────

def evaluate_quality(
    real_df:  pd.DataFrame,
    fake_df:  pd.DataFrame,
    features: list[str] = FEATURE_COLS,
) -> dict:
    """
    Evaluate synthetic data quality:
      • KS Test p-value per feature (higher = more similar distributions)
      • Tabular FID (squared distance between mean + covariance statistics)
    """
    ks_results = {}
    for col in features:
        if col in real_df.columns and col in fake_df.columns:
            stat, p_val = ks_2samp(real_df[col].dropna(), fake_df[col].dropna())
            ks_results[col] = {"ks_stat": round(stat, 4), "p_value": round(p_val, 4)}

    # Tabular FID
    real_feats = real_df[features].dropna().values
    fake_feats = fake_df[features].dropna().values
    mu_r, mu_f = real_feats.mean(0), fake_feats.mean(0)
    cov_r  = np.cov(real_feats, rowvar=False)
    cov_f  = np.cov(fake_feats, rowvar=False)
    diff   = mu_r - mu_f
    mean_dist  = float(np.dot(diff, diff))
    cov_dist   = float(np.linalg.norm(cov_r - cov_f, "fro"))
    tabular_fid = mean_dist + cov_dist

    passed = sum(1 for v in ks_results.values() if v["p_value"] > 0.05)
    logger.info(
        f"KS Test: {passed}/{len(ks_results)} features pass p>0.05  |  "
        f"Tabular FID: {tabular_fid:.4f}"
    )
    return {
        "ks_results":  ks_results,
        "tabular_fid": tabular_fid,
        "features_passing_ks": passed,
    }


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    result = train_wgan_gp()
    real_df = pd.read_csv(ROOT / "data" / "processed" / "crop_data_clean.csv")
    synth_df = generate_samples(1000, "Rice", "Loamy", result)
    quality  = evaluate_quality(real_df, synth_df)

    synth_df.to_csv(SYNTH_DIR / "synthetic_crop_data.csv", index=False)
    logger.success(f"Synthetic data saved → {SYNTH_DIR / 'synthetic_crop_data.csv'}")
    logger.success(f"Quality: {json.dumps(quality['ks_results'], indent=2)}")
    logger.success(f"Tabular FID: {quality['tabular_fid']:.4f}")


if __name__ == "__main__":
    main()
