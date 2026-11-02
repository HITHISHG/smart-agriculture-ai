"""
src/db.py
────────────────────────────────────────────────────────────────
SQLAlchemy ORM models + session factory for the Smart Agriculture
SQLite database.

Usage:
    from src.db import SessionLocal, SensorLog, MLPrediction, ...

    with SessionLocal() as session:
        session.add(MLPrediction(...))
        session.commit()
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    Boolean, Column, Float, ForeignKey,
    Index, Integer, String, Text, create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker, relationship

# ── Database path ─────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "smart_agri.db"
DB_URL  = f"sqlite:///{DB_PATH}"

engine = create_engine(
    DB_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)
SessionLocal: sessionmaker[Session] = sessionmaker(
    autocommit=False, autoflush=False, bind=engine
)


# ── Base ──────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── ORM Models ────────────────────────────────────────────────

class SensorLog(Base):
    __tablename__ = "sensor_logs"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    farm_id     = Column(Integer, nullable=False, index=True)
    timestamp   = Column(String, nullable=False)
    crop_type   = Column(String, nullable=False)
    soil_type   = Column(String)
    temperature = Column(Float)
    humidity    = Column(Float)
    rainfall    = Column(Float)
    soil_pH     = Column(Float)
    soil_N      = Column(Float)
    soil_P      = Column(Float)
    soil_K      = Column(Float)
    growing_degree_days  = Column(Float)
    drought_stress_index = Column(Float)
    pest_pressure        = Column(Float)
    nutrient_score       = Column(Float)
    created_at  = Column(String, default=lambda: datetime.utcnow().isoformat())

    predictions = relationship("MLPrediction", back_populates="sensor_log")


class MLPrediction(Base):
    __tablename__ = "ml_predictions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    sensor_log_id   = Column(Integer, ForeignKey("sensor_logs.id"))
    farm_id         = Column(Integer, nullable=False, index=True)
    crop_type       = Column(String, nullable=False)
    model_name      = Column(String, nullable=False, index=True)
    predicted_yield = Column(Float, nullable=False)
    actual_yield    = Column(Float)
    r2_score        = Column(Float)
    rmse            = Column(Float)
    mae             = Column(Float)
    shap_values     = Column(Text)   # JSON blob
    confidence_low  = Column(Float)
    confidence_high = Column(Float)
    created_at      = Column(String, default=lambda: datetime.utcnow().isoformat())

    sensor_log = relationship("SensorLog", back_populates="predictions")

    def set_shap(self, shap_dict: dict) -> None:
        self.shap_values = json.dumps(shap_dict)

    def get_shap(self) -> dict:
        return json.loads(self.shap_values) if self.shap_values else {}


class CNNPrediction(Base):
    __tablename__ = "cnn_predictions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    farm_id         = Column(Integer)
    image_filename  = Column(String, nullable=False)
    predicted_class = Column(String, nullable=False)
    confidence      = Column(Float, nullable=False)
    prob_healthy    = Column(Float)
    prob_stressed   = Column(Float)
    prob_pest       = Column(Float)
    model_version   = Column(String, default="efficientnet-b0-v1")
    created_at      = Column(String, default=lambda: datetime.utcnow().isoformat())


class NLPResult(Base):
    __tablename__ = "nlp_results"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    source_text    = Column(Text, nullable=False)
    classification = Column(String)
    confidence     = Column(Float)
    entities       = Column(Text)   # JSON list
    model_name     = Column(String)
    created_at     = Column(String, default=lambda: datetime.utcnow().isoformat())

    def set_entities(self, entities: list[dict]) -> None:
        self.entities = json.dumps(entities)

    def get_entities(self) -> list[dict]:
        return json.loads(self.entities) if self.entities else []


class AgentAction(Base):
    __tablename__ = "agent_actions"

    id             = Column(Integer, primary_key=True, autoincrement=True)
    session_id     = Column(String, nullable=False, index=True)
    farm_id        = Column(Integer)
    action_type    = Column(String, nullable=False)
    action_params  = Column(Text)   # JSON
    reasoning      = Column(Text)
    status         = Column(String, default="pending")
    outcome        = Column(Text)
    human_approved = Column(Integer, default=0)
    created_at     = Column(String, default=lambda: datetime.utcnow().isoformat())
    executed_at    = Column(String)

    def set_params(self, params: dict) -> None:
        self.action_params = json.dumps(params)

    def get_params(self) -> dict:
        return json.loads(self.action_params) if self.action_params else {}


class SimulationRun(Base):
    __tablename__ = "simulation_runs"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    run_id          = Column(String, nullable=False, unique=True)
    farm_id         = Column(Integer, nullable=False)
    crop_type       = Column(String, nullable=False)
    start_date      = Column(String, nullable=False)
    end_date        = Column(String, nullable=False)
    initial_yield   = Column(Float)
    final_yield     = Column(Float)
    yield_delta_pct = Column(Float)
    total_actions   = Column(Integer, default=0)
    report_json     = Column(Text)
    created_at      = Column(String, default=lambda: datetime.utcnow().isoformat())

    def set_report(self, report: dict) -> None:
        self.report_json = json.dumps(report)

    def get_report(self) -> dict:
        return json.loads(self.report_json) if self.report_json else {}


class SyntheticDataBatch(Base):
    __tablename__ = "synthetic_data_batches"

    id                    = Column(Integer, primary_key=True, autoincrement=True)
    batch_id              = Column(String, nullable=False, unique=True)
    model_type            = Column(String, nullable=False)
    n_samples             = Column(Integer, nullable=False)
    ks_p_value            = Column(Float)
    fid_score             = Column(Float)
    rmse_improvement_pct  = Column(Float)
    created_at            = Column(String, default=lambda: datetime.utcnow().isoformat())


# ── Helpers ───────────────────────────────────────────────────

def init_db() -> None:
    """Create all tables (idempotent)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency – yields a DB session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
