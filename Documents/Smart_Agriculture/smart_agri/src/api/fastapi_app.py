"""
src/api/fastapi_app.py
────────────────────────────────────────────────────────────────
FastAPI application — Smart Agriculture API

Endpoints:
  GET  /health                  – liveness check
  POST /api/v1/predict/ml       – ML yield prediction
  POST /api/v1/predict/lstm     – LSTM time-series prediction
  POST /api/v1/predict/cnn      – CNN image classification
  POST /api/v1/nlp/analyze      – NER + text classification
  POST /api/v1/agent/run        – Trigger agentic pipeline
  GET  /api/v1/history/{farm_id}– Prediction history
  GET  /api/v1/simulations      – Simulation run list

Run:
    uvicorn src.api.fastapi_app:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.db import init_db
from src.api.routers import ml_router, lstm_router, cnn_router, nlp_router, agent_router, history_router

ROOT = Path(__file__).resolve().parents[2]


# ── Lifespan ──────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Smart Agriculture API …")
    init_db()
    logger.success("Database initialised.")
    yield
    logger.info("API shutting down.")


# ── App ───────────────────────────────────────────────────────

app = FastAPI(
    title       = "Smart Agriculture – Crop Yield Optimization API",
    description = (
        "Production-grade ML/DL/NLP/Agentic AI API for crop yield prediction, "
        "image health classification, NLP field-report analysis, and autonomous "
        "farming action planning."
    ),
    version     = "1.0.0",
    docs_url    = "/docs",
    redoc_url   = "/redoc",
    lifespan    = lifespan,
)

# CORS – allow Streamlit UI
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
    allow_credentials = True,
)


# ── Global exception handler ──────────────────────────────────

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(f"Unhandled error on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": str(exc), "path": str(request.url)},
    )


# ── Health check ──────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check() -> dict:
    return {
        "status":  "ok",
        "version": "1.0.0",
        "service": "smart-agri-api",
    }


# ── Include routers ───────────────────────────────────────────

app.include_router(ml_router,      prefix="/api/v1/predict",  tags=["ML Prediction"])
app.include_router(lstm_router,    prefix="/api/v1/predict",  tags=["LSTM Prediction"])
app.include_router(cnn_router,     prefix="/api/v1/predict",  tags=["CNN Classification"])
app.include_router(nlp_router,     prefix="/api/v1/nlp",      tags=["NLP Analysis"])
app.include_router(agent_router,   prefix="/api/v1/agent",    tags=["Agentic AI"])
app.include_router(history_router, prefix="/api/v1",          tags=["History"])
