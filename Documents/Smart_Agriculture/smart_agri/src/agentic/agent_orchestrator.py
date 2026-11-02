"""
src/agentic/agent_orchestrator.py
────────────────────────────────────────────────────────────────
Phase 5 – ReAct Agent Orchestrator

Loop:
  Perception → Reasoning → Planning → Action (→ Human Approval) → Repeat

Perception:
  Calls MCP tools: get_soil_moisture, get_forecast, get_crop_status

Reasoning:
  Invokes SLM (Ollama / rule-based fallback) to interpret sensor data
  and generate a Farming Plan.

Planning:
  Schedules actions: irrigate, fertilize, pest_control, alert_farmer
  Each action is stored in DB with status='pending'

Human-in-the-loop:
  If auto_approve=False, returns pending actions for UI confirmation.
  Otherwise auto-executes all planned actions.

Run:
    python -m src.agentic.agent_orchestrator
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

ROOT = Path(__file__).resolve().parents[2]


# ── ReAct loop ────────────────────────────────────────────────

class SmartAgriAgent:
    """
    ReAct (Reason + Act) agent for Smart Agriculture.

    Each step:
      1. Perceive: Gather fresh sensor + model data
      2. Reason:   Use SLM to generate action plan
      3. Plan:     Parse plan into concrete tool calls
      4. Act:      Execute or queue for human approval
    """

    def __init__(
        self,
        session_id:   str,
        farm_context: dict,
        db_session,
        max_steps:    int  = 5,
        auto_approve: bool = False,
    ) -> None:
        self.session_id   = session_id
        self.farm_context = farm_context
        self.db_session   = db_session
        self.max_steps    = max_steps
        self.auto_approve = auto_approve
        self.steps_done   = 0
        self.memory: list[dict] = []   # agent working memory

    # ── Perception ────────────────────────────────────────────

    def perceive(self) -> dict:
        """Collect fresh data from MCP tools."""
        farm_id   = self.farm_context.get("farm_id", 1)
        crop_type = self.farm_context.get("crop_type", "Rice")

        from src.agentic.tools import call_tool
        soil     = call_tool("get_soil_moisture", farm_id=farm_id)
        forecast = call_tool("get_forecast",      farm_id=farm_id, days=7)
        status   = call_tool("get_crop_status",   farm_id=farm_id, crop_type=crop_type)

        perception = {
            "soil_moisture":  soil,
            "forecast":       forecast,
            "crop_status":    status,
            "farm_context":   self.farm_context,
        }
        self.memory.append({"step": self.steps_done, "perception": perception})
        logger.info(
            f"[Agent] Perception → soil={soil['moisture_pct']}% "
            f"CNN={status['cnn_status']} LSTM={status['lstm_health_score']}"
        )
        return perception

    # ── Reasoning ─────────────────────────────────────────────

    def reason(self, perception: dict) -> str:
        """Use SLM to generate actionable advice from perception data."""
        ctx = {
            **self.farm_context,
            "soil_moisture_pct":  perception["soil_moisture"]["moisture_pct"],
            "moisture_status":    perception["soil_moisture"]["status"],
            "lstm_health_score":  perception["crop_status"]["lstm_health_score"],
            "cnn_status":         perception["crop_status"]["cnn_status"],
            "forecast_7d_rain_mm":sum(
                d["rainfall_mm"] for d in perception["forecast"]["forecast"]
            ),
        }
        try:
            from src.slm.ollama_deploy import get_farming_advice
            advice = get_farming_advice(ctx)
        except Exception as exc:
            logger.warning(f"SLM reasoning fallback: {exc}")
            from src.slm.ollama_deploy import _rule_based_advice
            advice = _rule_based_advice(ctx)

        logger.info(f"[Agent] Reasoning complete. Advice length: {len(advice)} chars")
        self.memory.append({"step": self.steps_done, "reasoning": advice})
        return advice

    # ── Planning ──────────────────────────────────────────────

    def plan(self, perception: dict, advice: str) -> list[dict]:
        """
        Convert perception + advice into concrete action list.
        Returns list of {action_type, params, reasoning}.
        """
        actions: list[dict] = []
        farm_id = self.farm_context.get("farm_id", 1)

        soil    = perception["soil_moisture"]
        status  = perception["crop_status"]
        dsi     = self.farm_context.get("drought_stress_index", 0)
        pest    = self.farm_context.get("pest_pressure", 0)
        soil_n  = self.farm_context.get("soil_N", 150)

        # ── Rule 1: Irrigation ────────────────────────────────
        if soil["status"] in ("critical_dry", "dry") or dsi > 0.45:
            amount = 40.0 if soil["status"] == "critical_dry" else 25.0
            actions.append({
                "action_type": "irrigate",
                "params":      {"farm_id": farm_id, "amount_mm": amount,
                                "method": "drip", "duration_hrs": amount / 10},
                "reasoning":   (
                    f"Soil moisture at {soil['moisture_pct']}% ({soil['status']}) "
                    f"+ DSI={dsi:.2f}. Immediate drip irrigation required."
                ),
            })

        # ── Rule 2: Fertilize ─────────────────────────────────
        if soil_n < 120:
            rate = 80.0 if soil_n < 90 else 50.0
            actions.append({
                "action_type": "fertilize",
                "params":      {"farm_id": farm_id, "fertilizer": "urea",
                                "rate_kg_ha": rate, "method": "broadcast"},
                "reasoning":   (
                    f"Soil nitrogen = {soil_n:.0f} ppm (critical < 120 ppm). "
                    f"Apply urea {rate} kg/ha."
                ),
            })

        # ── Rule 3: Pest control ──────────────────────────────
        if pest > 0.35 or status["cnn_status"] == "pest":
            actions.append({
                "action_type": "pest_control",
                "params":      {"farm_id": farm_id, "treatment": "neem_oil_3pct",
                                "application": "foliar_spray", "coverage_pct": 100},
                "reasoning":   (
                    f"Pest pressure = {pest:.2f} | CNN = {status['cnn_status']}. "
                    "Emergency pest control required."
                ),
            })

        # ── Rule 4: Alert if critical ─────────────────────────
        critical_conditions = (
            soil["status"] == "critical_dry" or
            pest > 0.6 or
            status["lstm_health_score"] < 0.4
        )
        if critical_conditions:
            msg = (
                f"URGENT: Farm {farm_id} requires immediate attention. "
                f"Soil={soil['status']}, Pest={pest:.2f}, "
                f"Health={status['lstm_health_score']:.2f}"
            )
            actions.append({
                "action_type": "alert",
                "params":      {"farm_id": farm_id, "message": msg,
                                "priority": "urgent"},
                "reasoning":   "Multiple critical parameters exceeded thresholds.",
            })

        if not actions:
            logger.info("[Agent] Planning: No critical actions required.")
        else:
            logger.info(f"[Agent] Planning: {len(actions)} action(s) planned.")

        self.memory.append({"step": self.steps_done, "plan": [a["action_type"] for a in actions]})
        return actions

    # ── Action execution ──────────────────────────────────────

    def act(self, actions: list[dict]) -> list[dict]:
        """
        Store actions in DB and optionally execute them.
        Returns list of ActionItem dicts for the API response.
        """
        from src.db import AgentAction
        from src.api.routers.agent_router import ActionItem

        executed = []
        for action in actions:
            record = AgentAction(
                session_id  = self.session_id,
                farm_id     = self.farm_context.get("farm_id", 1),
                action_type = action["action_type"],
                reasoning   = action["reasoning"],
                status      = "pending",
            )
            record.set_params(action["params"])

            if self.auto_approve:
                # Execute immediately via MCP tool
                tool_name = {
                    "irrigate":     "adjust_irrigation",
                    "fertilize":    "apply_fertilizer",
                    "pest_control": "apply_pest_control",
                    "alert":        "alert_farmer",
                }.get(action["action_type"])

                if tool_name:
                    from src.agentic.tools import call_tool
                    try:
                        result = call_tool(tool_name, **action["params"])
                        record.status      = "executed"
                        record.human_approved = 1
                        record.outcome     = json.dumps(result)
                        record.executed_at = datetime.utcnow().isoformat()
                        logger.success(f"[Agent] Executed: {tool_name}")
                    except Exception as exc:
                        record.status  = "failed"
                        record.outcome = str(exc)

            try:
                self.db_session.add(record)
                self.db_session.commit()
                self.db_session.refresh(record)
                record_id = record.id
            except Exception as db_exc:
                logger.warning(f"DB write failed: {db_exc}")
                self.db_session.rollback()
                record_id = None

            executed.append(ActionItem(
                action_id   = record_id or 0,
                action_type = action["action_type"],
                params      = action["params"],
                reasoning   = action["reasoning"],
                status      = record.status,
            ))
        return executed

    # ── Main run loop ─────────────────────────────────────────

    def run(self) -> dict:
        """Execute the full ReAct loop and return results."""
        all_actions = []
        advice = ""

        for step in range(self.max_steps):
            self.steps_done = step
            logger.info(f"[Agent] Step {step + 1}/{self.max_steps}")

            perception = self.perceive()
            advice     = self.reason(perception)
            plan       = self.plan(perception, advice)
            executed   = self.act(plan)
            all_actions.extend(executed)

            # Stop if no actions needed (stable state)
            if not plan:
                logger.info("[Agent] Stable state reached. Stopping loop.")
                break

            # Only one planning loop needed for non-simulation mode
            if not self.auto_approve:
                break

        return {
            "session_id": self.session_id,
            "actions":    all_actions,
            "advice":     advice,
            "steps":      self.steps_done + 1,
            "memory":     self.memory,
        }


# ── Entry function for API router ─────────────────────────────

def run_agent_pipeline(
    session_id:   str,
    farm_context: dict,
    db_session,
) -> dict:
    """Called by FastAPI agent_router."""
    auto_approve = farm_context.pop("auto_approve", False)
    agent = SmartAgriAgent(
        session_id   = session_id,
        farm_context = farm_context,
        db_session   = db_session,
        auto_approve = auto_approve,
    )
    return agent.run()


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    from src.db import SessionLocal, init_db

    init_db()
    context = {
        "farm_id":              3,
        "crop_type":            "Maize",
        "temperature":          36.0,
        "humidity":             65.0,
        "rainfall":             0.5,
        "soil_N":               88.0,
        "soil_P":               25.0,
        "soil_K":               180.0,
        "soil_pH":              6.3,
        "drought_stress_index": 0.72,
        "pest_pressure":        0.55,
        "cnn_status":           "pest",
        "lstm_health_score":    0.38,
        "auto_approve":         True,
    }

    with SessionLocal() as session:
        result = run_agent_pipeline(
            session_id   = str(uuid.uuid4()),
            farm_context = context,
            db_session   = session,
        )

    logger.success(f"Agent run complete. Actions: {len(result['actions'])}")
    print("\nADVICE:\n" + result["advice"])
