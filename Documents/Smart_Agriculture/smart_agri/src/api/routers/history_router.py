"""
src/api/routers/history_router.py
────────────────────────────────────────────────────────────────
GET /api/v1/history/{farm_id}    – ML prediction history
GET /api/v1/history/cnn/{farm_id}– CNN prediction history
GET /api/v1/history/nlp          – NLP analysis history
GET /api/v1/simulations          – Simulation run list
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.db import (
    MLPrediction, CNNPrediction, NLPResult,
    SimulationRun, get_session,
)

router = APIRouter()


@router.get("/history/{farm_id}")
async def get_ml_history(
    farm_id: int,
    limit:   int = Query(50, ge=1, le=500),
    session: Session = Depends(get_session),
) -> dict:
    """Return ML prediction history for a given farm."""
    records = (
        session.query(MLPrediction)
        .filter(MLPrediction.farm_id == farm_id)
        .order_by(MLPrediction.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "farm_id": farm_id,
        "count":   len(records),
        "predictions": [
            {
                "id":             r.id,
                "crop_type":      r.crop_type,
                "model_name":     r.model_name,
                "predicted_yield":r.predicted_yield,
                "actual_yield":   r.actual_yield,
                "r2":             r.r2_score,
                "rmse":           r.rmse,
                "created_at":     r.created_at,
            }
            for r in records
        ],
    }


@router.get("/history/cnn/{farm_id}")
async def get_cnn_history(
    farm_id: int,
    limit:   int = Query(50, ge=1, le=500),
    session: Session = Depends(get_session),
) -> dict:
    """Return CNN classification history for a given farm."""
    records = (
        session.query(CNNPrediction)
        .filter(CNNPrediction.farm_id == farm_id)
        .order_by(CNNPrediction.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "farm_id": farm_id,
        "count":   len(records),
        "predictions": [
            {
                "id":              r.id,
                "image_filename":  r.image_filename,
                "predicted_class": r.predicted_class,
                "confidence":      r.confidence,
                "probabilities": {
                    "healthy":  r.prob_healthy,
                    "stressed": r.prob_stressed,
                    "pest":     r.prob_pest,
                },
                "created_at": r.created_at,
            }
            for r in records
        ],
    }


@router.get("/history/nlp")
async def get_nlp_history(
    limit:   int = Query(50, ge=1, le=500),
    session: Session = Depends(get_session),
) -> dict:
    """Return recent NLP analysis results."""
    records = (
        session.query(NLPResult)
        .order_by(NLPResult.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(records),
        "results": [
            {
                "id":             r.id,
                "classification": r.classification,
                "confidence":     r.confidence,
                "entities":       r.get_entities(),
                "model_name":     r.model_name,
                "created_at":     r.created_at,
                "text_preview":   r.source_text[:100],
            }
            for r in records
        ],
    }


@router.get("/simulations")
async def get_simulations(
    limit:   int = Query(20, ge=1, le=100),
    session: Session = Depends(get_session),
) -> dict:
    """List simulation runs."""
    records = (
        session.query(SimulationRun)
        .order_by(SimulationRun.created_at.desc())
        .limit(limit)
        .all()
    )
    return {
        "count": len(records),
        "simulations": [
            {
                "run_id":           r.run_id,
                "farm_id":          r.farm_id,
                "crop_type":        r.crop_type,
                "start_date":       r.start_date,
                "end_date":         r.end_date,
                "initial_yield":    r.initial_yield,
                "final_yield":      r.final_yield,
                "yield_delta_pct":  r.yield_delta_pct,
                "total_actions":    r.total_actions,
                "created_at":       r.created_at,
            }
            for r in records
        ],
    }
