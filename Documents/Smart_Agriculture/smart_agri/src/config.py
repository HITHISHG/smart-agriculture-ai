"""
src/config.py
────────────────────────────────────────────────────────────────
Centralised configuration via pydantic-settings.
All values can be overridden by environment variables or .env file.
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── Paths ─────────────────────────────────────────────────
    root_dir:    Path = ROOT
    data_dir:    Path = ROOT / "data"
    raw_dir:     Path = ROOT / "data" / "raw"
    processed_dir: Path = ROOT / "data" / "processed"
    synthetic_dir: Path = ROOT / "data" / "synthetic"
    models_dir:  Path = ROOT / "models"
    checkpoints_dir: Path = ROOT / "models" / "checkpoints"

    # ── Database ──────────────────────────────────────────────
    db_path: Path = ROOT / "data" / "smart_agri.db"

    # ── API ───────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_reload: bool = True
    api_workers: int = 1

    # ── Streamlit ─────────────────────────────────────────────
    streamlit_port: int = 8501

    # ── ML Training ───────────────────────────────────────────
    ml_n_trials: int = 50          # Optuna trials
    ml_cv_folds: int = 5
    random_seed: int = 42
    test_size:   float = 0.2
    val_size:    float = 0.1

    # ── LSTM / DL ─────────────────────────────────────────────
    lstm_seq_len:    int   = 90    # days of history
    lstm_epochs:     int   = 100
    lstm_batch_size: int   = 64
    lstm_lr:         float = 1e-3
    lstm_patience:   int   = 10    # early stopping

    # ── CNN ───────────────────────────────────────────────────
    cnn_epochs:      int   = 30
    cnn_batch_size:  int   = 32
    cnn_lr:          float = 1e-4
    cnn_fine_tune_layers: int = 10
    img_size:        int   = 224

    # ── NLP / BERT ────────────────────────────────────────────
    ner_model:       str   = "distilbert-base-uncased"
    clf_model:       str   = "bert-base-uncased"
    nlp_epochs:      int   = 5
    nlp_batch_size:  int   = 16
    nlp_max_length:  int   = 256

    # ── SLM / Phi-3 ───────────────────────────────────────────
    slm_base_model:  str   = "microsoft/Phi-3-mini-4k-instruct"
    slm_lora_r:      int   = 16
    slm_lora_alpha:  int   = 32
    slm_epochs:      int   = 3
    slm_batch_size:  int   = 4
    ollama_model:    str   = "smart-agri-phi3"
    ollama_base_url: str   = "http://localhost:11434"

    # ── GAN ───────────────────────────────────────────────────
    gan_epochs:     int   = 200
    gan_batch_size: int   = 64
    gan_latent_dim: int   = 64
    gan_n_critic:   int   = 5      # WGAN-GP critic steps

    # ── Agent ─────────────────────────────────────────────────
    agent_max_steps: int  = 10
    agent_fallback:  bool = True   # use rule-based if LLM fails

    # ── Vector store ──────────────────────────────────────────
    vector_store: str = "faiss"    # faiss | chroma
    faiss_index_path: Path = ROOT / "models" / "faiss_index"
    chroma_persist_dir: Path = ROOT / "models" / "chroma"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Module-level convenience alias
settings = get_settings()
