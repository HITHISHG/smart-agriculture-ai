"""
setup.py
────────────────────────────────────────────────────────────────
One-shot project bootstrap:
  1. Creates the SQLite database and all tables via SQLAlchemy
  2. Runs Phase-0 data generation (sensor data + images)
  3. Confirms environment versions

Run once after cloning:
    python setup.py
"""

from __future__ import annotations

import sys
import sqlite3
from pathlib import Path

from loguru import logger

ROOT = Path(__file__).resolve().parent

# ── Version guard ─────────────────────────────────────────────
def _check_python() -> None:
    major, minor = sys.version_info[:2]
    if (major, minor) < (3, 10):
        raise RuntimeError(f"Python 3.10+ required. Found {major}.{minor}")
    logger.info(f"Python {major}.{minor} – OK")


# ── Database bootstrap ────────────────────────────────────────
DB_PATH = ROOT / "data" / "smart_agri.db"


def init_database() -> None:
    """Create all SQLite tables if they don't exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    ddl = """
    -- ─────────────────────────────────────────────────────────
    -- Table: sensor_logs
    --   Raw IoT telemetry ingested from field sensors.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS sensor_logs (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        farm_id         INTEGER  NOT NULL,
        timestamp       TEXT     NOT NULL,
        crop_type       TEXT     NOT NULL,
        soil_type       TEXT,
        temperature     REAL,
        humidity        REAL,
        rainfall        REAL,
        soil_pH         REAL,
        soil_N          REAL,
        soil_P          REAL,
        soil_K          REAL,
        growing_degree_days   REAL,
        drought_stress_index  REAL,
        pest_pressure         REAL,
        nutrient_score        REAL,
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: ml_predictions
    --   Results from the ML/DL yield-prediction models.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS ml_predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        sensor_log_id   INTEGER REFERENCES sensor_logs(id),
        farm_id         INTEGER  NOT NULL,
        crop_type       TEXT     NOT NULL,
        model_name      TEXT     NOT NULL,   -- rf | xgb | lgbm | lstm | ensemble
        predicted_yield REAL     NOT NULL,
        actual_yield    REAL,
        r2_score        REAL,
        rmse            REAL,
        mae             REAL,
        shap_values     TEXT,                -- JSON blob of feature importances
        confidence_low  REAL,
        confidence_high REAL,
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: cnn_predictions
    --   Results from the CNN image-classification model.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS cnn_predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        farm_id         INTEGER,
        image_filename  TEXT     NOT NULL,
        predicted_class TEXT     NOT NULL,   -- healthy | stressed | pest
        confidence      REAL     NOT NULL,
        prob_healthy    REAL,
        prob_stressed   REAL,
        prob_pest       REAL,
        model_version   TEXT DEFAULT 'efficientnet-b0-v1',
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: nlp_results
    --   NER entities and text-classification results.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS nlp_results (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        source_text     TEXT     NOT NULL,
        classification  TEXT,                -- Urgent_Pest | Nutrient_Deficiency | Normal_Update
        confidence      REAL,
        entities        TEXT,                -- JSON: [{text, label, start, end}, ...]
        model_name      TEXT,                -- bert-ner | bert-classifier | tfidf-lr
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: agent_actions
    --   Every decision and outcome logged by the agentic system.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS agent_actions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id      TEXT     NOT NULL,
        farm_id         INTEGER,
        action_type     TEXT     NOT NULL,   -- irrigate | fertilize | pest_control | alert
        action_params   TEXT,                -- JSON payload sent to MCP tool
        reasoning       TEXT,                -- SLM-generated rationale
        status          TEXT DEFAULT 'pending',  -- pending | approved | rejected | executed
        outcome         TEXT,                -- observed yield delta, status after action
        human_approved  INTEGER DEFAULT 0,   -- 0=auto, 1=human confirmed, -1=overridden
        created_at      TEXT DEFAULT (datetime('now')),
        executed_at     TEXT
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: simulation_runs
    --   1-year autonomous field simulation records.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS simulation_runs (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        run_id          TEXT     NOT NULL UNIQUE,
        farm_id         INTEGER  NOT NULL,
        crop_type       TEXT     NOT NULL,
        start_date      TEXT     NOT NULL,
        end_date        TEXT     NOT NULL,
        initial_yield   REAL,
        final_yield     REAL,
        yield_delta_pct REAL,
        total_actions   INTEGER DEFAULT 0,
        report_json     TEXT,                -- full simulation report as JSON
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Table: synthetic_data_batches
    --   Tracks GAN-generated synthetic data batches.
    -- ─────────────────────────────────────────────────────────
    CREATE TABLE IF NOT EXISTS synthetic_data_batches (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        batch_id        TEXT     NOT NULL UNIQUE,
        model_type      TEXT     NOT NULL,   -- cgan | timegan
        n_samples       INTEGER  NOT NULL,
        ks_p_value      REAL,
        fid_score       REAL,
        rmse_improvement_pct REAL,
        created_at      TEXT DEFAULT (datetime('now'))
    );

    -- ─────────────────────────────────────────────────────────
    -- Indexes for query performance
    -- ─────────────────────────────────────────────────────────
    CREATE INDEX IF NOT EXISTS idx_sensor_farm     ON sensor_logs(farm_id);
    CREATE INDEX IF NOT EXISTS idx_pred_farm       ON ml_predictions(farm_id);
    CREATE INDEX IF NOT EXISTS idx_pred_model      ON ml_predictions(model_name);
    CREATE INDEX IF NOT EXISTS idx_agent_session   ON agent_actions(session_id);
    CREATE INDEX IF NOT EXISTS idx_agent_farm      ON agent_actions(farm_id);
    CREATE INDEX IF NOT EXISTS idx_sim_run         ON simulation_runs(run_id);
    """

    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(ddl)
        conn.commit()
        logger.success(f"Database initialised → {DB_PATH}")
    finally:
        conn.close()


# ── Data generation ───────────────────────────────────────────

def generate_data() -> None:
    """Run sensor simulator and image loader."""
    try:
        from src.data_ingestion.sensor_simulator import main as sim_main
        sim_main()
    except Exception as exc:
        logger.warning(f"Sensor simulator skipped: {exc}")

    try:
        from src.data_ingestion.image_loader import main as img_main
        img_main()
    except Exception as exc:
        logger.warning(f"Image loader skipped: {exc}")


# ── __init__ files ────────────────────────────────────────────

def _touch_inits() -> None:
    """Ensure all src sub-packages have __init__.py."""
    src = ROOT / "src"
    for pkg in [
        src,
        src / "data_ingestion",
        src / "preprocessing",
        src / "ml_models",
        src / "dl_models",
        src / "nlp_pipeline",
        src / "slm",
        src / "generative",
        src / "agentic",
        src / "api",
        src / "api" / "routers",
        src / "ui",
    ]:
        init = pkg / "__init__.py"
        if not init.exists():
            init.write_text(f"# {pkg.name} package\n")
    logger.info("__init__.py files verified.")


# ── Entry point ───────────────────────────────────────────────

def main() -> None:
    logger.info("=" * 60)
    logger.info("  Smart Agriculture – Project Setup")
    logger.info("=" * 60)
    _check_python()
    _touch_inits()
    init_database()
    generate_data()
    logger.success("Setup complete. You may now run: uvicorn src.api.fastapi_app:app --reload")


if __name__ == "__main__":
    main()
