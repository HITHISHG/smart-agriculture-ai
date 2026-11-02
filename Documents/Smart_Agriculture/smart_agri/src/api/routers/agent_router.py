"""
src/api/routers/agent_router.py
────────────────────────────────────────────────────────────────
POST /api/v1/agent/run
  – Trigger the ReAct agentic pipeline for a given farm
  – Returns the planned actions and SLM-generated advice
GET  /api/v1/agent/actions/{session_id}
  – Retrieve all actions for a session
PATCH /api/v1/agent/actions/{action_id}/approve
  – Human-in-the-loop: approve or reject an action
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Literal, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from loguru import logger
from sqlalchemy.orm import Session

from src.db import AgentAction, get_session

router = APIRouter()


# ── Schemas ───────────────────────────────────────────────────

class AgentRunRequest(BaseModel):
    farm_id:     int   = Field(1)
    crop_type:   str   = Field("Rice")
    temperature: float = Field(30.0)
    humidity:    float = Field(70.0)
    rainfall:    float = Field(3.0)
    soil_N:      float = Field(140.0)
    soil_P:      float = Field(28.0)
    soil_K:      float = Field(190.0)
    soil_pH:     float = Field(6.5)
    drought_stress_index: float = Field(0.3, ge=0, le=1)
    pest_pressure:        float = Field(0.1, ge=0, le=1)
    lstm_health_score:    float = Field(0.7, ge=0, le=1,
        description="Health score from LSTM (0=bad, 1=good)")
    cnn_status:    str  = Field("healthy",
        description="CNN prediction: healthy | stressed | pest")
    auto_approve:  bool = Field(False, description="Auto-approve all actions")


class ActionItem(BaseModel):
    action_id:   int
    action_type: str
    params:      dict
    reasoning:   str
    status:      str


class AgentRunResponse(BaseModel):
    session_id:  str
    farm_id:     int
    actions:     List[ActionItem]
    advice:      str
    timestamp:   str


class ApprovalRequest(BaseModel):
    decision: Literal["approve", "reject"] = "approve"
    override_note: str = ""


# ── Run agent ─────────────────────────────────────────────────

@router.post("/run", response_model=AgentRunResponse)
async def run_agent(
    req:     AgentRunRequest,
    session: Session = Depends(get_session),
) -> AgentRunResponse:
    """
    Trigger the ReAct agentic loop for a farm.
    Returns planned actions (pending human approval unless auto_approve=True).
    """
    session_id = str(uuid.uuid4())

    try:
        from src.agentic.agent_orchestrator import run_agent_pipeline
        result = run_agent_pipeline(
            session_id = session_id,
            farm_context = req.model_dump(),
            db_session   = session,
        )
        actions = result["actions"]
        advice  = result["advice"]

    except Exception as exc:
        logger.warning(f"Agent pipeline error: {exc}. Using rule-based.")
        actions, advice = _rule_based_plan(req, session_id, session)

    return AgentRunResponse(
        session_id = session_id,
        farm_id    = req.farm_id,
        actions    = actions,
        advice     = advice,
        timestamp  = datetime.utcnow().isoformat(),
    )


# ── Get session actions ────────────────────────────────────────

@router.get("/actions/{session_id}")
async def get_session_actions(
    session_id: str,
    session:    Session = Depends(get_session),
) -> dict:
    actions = session.query(AgentAction).filter(
        AgentAction.session_id == session_id
    ).all()
    return {
        "session_id": session_id,
        "actions": [
            {
                "id":          a.id,
                "action_type": a.action_type,
                "params":      a.get_params(),
                "reasoning":   a.reasoning,
                "status":      a.status,
                "created_at":  a.created_at,
            }
            for a in actions
        ]
    }


# ── Approve / reject ──────────────────────────────────────────

@router.patch("/actions/{action_id}/approve")
async def approve_action(
    action_id: int,
    req:       ApprovalRequest,
    session:   Session = Depends(get_session),
) -> dict:
    action = session.get(AgentAction, action_id)
    if not action:
        raise HTTPException(status_code=404, detail="Action not found")

    if req.decision == "approve":
        action.status         = "approved"
        action.human_approved = 1
        action.executed_at    = datetime.utcnow().isoformat()
    else:
        action.status         = "rejected"
        action.human_approved = -1
        action.outcome        = req.override_note

    try:
        session.commit()
    except Exception as exc:
        session.rollback()
        raise HTTPException(status_code=500, detail=str(exc))

    return {"action_id": action_id, "status": action.status}


# ── Rule-based fallback ───────────────────────────────────────

def _rule_based_plan(
    req: AgentRunRequest,
    session_id: str,
    session: Session,
) -> Tuple[List[ActionItem], str]:
    actions_raw = []
    reasoning_parts = []

    if req.drought_stress_index > 0.5:
        params = {"amount_mm": 30, "method": "drip", "duration_hrs": 4}
        reasoning_parts.append("High drought stress detected.")
        a = AgentAction(
            session_id  = session_id,
            farm_id     = req.farm_id,
            action_type = "irrigate",
            reasoning   = "Drought stress index > 0.5 – immediate irrigation required.",
            status      = "pending",
        )
        a.set_params(params)
        session.add(a)
        session.commit()
        session.refresh(a)
        actions_raw.append(ActionItem(
            action_id=a.id, action_type="irrigate",
            params=params, reasoning=a.reasoning, status=a.status
        ))

    if req.soil_N < 100:
        params = {"fertilizer": "urea", "rate_kg_ha": 60, "timing": "next_morning"}
        a = AgentAction(
            session_id  = session_id,
            farm_id     = req.farm_id,
            action_type = "fertilize",
            reasoning   = "Soil nitrogen critically low (< 100 ppm).",
            status      = "pending",
        )
        a.set_params(params)
        session.add(a)
        session.commit()
        session.refresh(a)
        actions_raw.append(ActionItem(
            action_id=a.id, action_type="fertilize",
            params=params, reasoning=a.reasoning, status=a.status
        ))

    if req.pest_pressure > 0.4 or req.cnn_status == "pest":
        params = {"treatment": "neem_oil_3pct", "application": "foliar_spray"}
        a = AgentAction(
            session_id  = session_id,
            farm_id     = req.farm_id,
            action_type = "pest_control",
            reasoning   = "Pest pressure detected via sensors or CNN image analysis.",
            status      = "pending",
        )
        a.set_params(params)
        session.add(a)
        session.commit()
        session.refresh(a)
        actions_raw.append(ActionItem(
            action_id=a.id, action_type="pest_control",
            params=params, reasoning=a.reasoning, status=a.status
        ))

    advice = (
        f"Rule-based farm advisory for Farm {req.farm_id} ({req.crop_type}): "
        + " | ".join(reasoning_parts) if reasoning_parts
        else "Farm conditions appear within normal range. Continue monitoring."
    )
    return actions_raw, advice
