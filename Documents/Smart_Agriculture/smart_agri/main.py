"""
main.py
────────────────────────────────────────────────────────────────
Smart Agriculture – Project Orchestration Entry Point

Modes:
  python main.py setup       – Init DB + generate data
  python main.py api         – Start FastAPI server
  python main.py ui          – Start Streamlit UI
  python main.py train ml    – Phase 1: Train ML models
  python main.py train lstm  – Phase 2: Train LSTM
  python main.py train cnn   – Phase 2: Train CNN
  python main.py train nlp   – Phase 3: Fine-tune NER + classifier
  python main.py train slm   – Phase 3: Fine-tune Phi-3 QLoRA
  python main.py train gan   – Phase 4: Train WGAN-GP
  python main.py augment     – Phase 4: Augment + retrain LSTM
  python main.py simulate    – Phase 5: Run 1-year simulation
  python main.py all         – Run full pipeline end-to-end
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent


def run_setup() -> None:
    logger.info("Running project setup …")
    import setup
    setup.main()


def start_api() -> None:
    logger.info("Starting FastAPI server on http://0.0.0.0:8000 …")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "src.api.fastapi_app:app",
        "--host", "0.0.0.0", "--port", "8000", "--reload",
    ], cwd=str(ROOT))


def start_ui() -> None:
    logger.info("Starting Streamlit UI on http://localhost:8501 …")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        "src/ui/streamlit_app.py",
        "--server.port", "8501",
        "--server.address", "0.0.0.0",
    ], cwd=str(ROOT))


def train_ml() -> None:
    from src.ml_models.train_ml import main as ml_main
    ml_main()


def train_lstm() -> None:
    from src.dl_models.lstm_attention import train_lstm as lstm_main
    lstm_main()


def train_cnn() -> None:
    from src.dl_models.cnn_transfer import train_cnn as cnn_main
    cnn_main()


def train_nlp() -> None:
    from src.nlp_pipeline.bert_ner import train_ner
    from src.nlp_pipeline.text_classifier import main as clf_main
    train_ner()
    clf_main()


def train_slm() -> None:
    from src.slm.finetune import finetune_phi3
    from src.slm.quantize_gguf import main as quant_main
    finetune_phi3()
    quant_main()


def train_gan() -> None:
    from src.generative.gan_synthetic import main as gan_main
    gan_main()


def run_augment() -> None:
    from src.generative.data_augmenter import augment_and_retrain
    augment_and_retrain()


def run_simulation(farm_id: int = 1, crop: str = "Rice") -> None:
    from src.agentic.simulation import run_simulation as sim
    from src.db import init_db
    init_db()
    report = sim(farm_id=farm_id, crop_type=crop)
    logger.success(f"Yield improvement: {report['yield_improvement_pct']:+.2f}%")


def run_all() -> None:
    logger.info("Running complete pipeline …")
    run_setup()
    train_ml()
    train_lstm()
    train_cnn()
    train_nlp()
    train_gan()
    run_augment()
    run_simulation()
    logger.success("Full pipeline complete!")


# ── CLI ───────────────────────────────────────────────────────

COMMANDS = {
    "setup":    run_setup,
    "api":      start_api,
    "ui":       start_ui,
    "augment":  run_augment,
    "simulate": run_simulation,
    "all":      run_all,
}

TRAIN_COMMANDS = {
    "ml":   train_ml,
    "lstm": train_lstm,
    "cnn":  train_cnn,
    "nlp":  train_nlp,
    "slm":  train_slm,
    "gan":  train_gan,
}


def main() -> None:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    cmd = args[0].lower()

    if cmd == "train":
        sub = args[1].lower() if len(args) > 1 else ""
        fn  = TRAIN_COMMANDS.get(sub)
        if fn:
            fn()
        else:
            logger.error(f"Unknown train target: '{sub}'. Choose: {list(TRAIN_COMMANDS)}")
    elif cmd in COMMANDS:
        COMMANDS[cmd]()
    else:
        logger.error(f"Unknown command: '{cmd}'. Available: {list(COMMANDS)}")


if __name__ == "__main__":
    main()
