"""
src/agentic/simulation.py
────────────────────────────────────────────────────────────────
Integration – 1-Year Autonomous Field Simulation

Runs a 365-day simulation in ~5 minutes (compressed time):
  • Each "week" → one agent cycle
  • Weather conditions vary seasonally
  • Agent autonomously irrigates, fertilizes, controls pests
  • Yield computed based on actions taken
  • Final report saved to docs/ and DB

Run:
    python -m src.agentic.simulation
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from loguru import logger

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
DOCS.mkdir(exist_ok=True)

CROP_YIELD_BASE = {
    "Rice": 3500, "Wheat": 3000, "Maize": 5000,
    "Sugarcane": 60000, "Cotton": 1800, "Soybean": 2500,
    "Tomato": 30000, "Potato": 25000, "Barley": 2800, "Millet": 2000,
}


def _seasonal_conditions(day_of_year: int, seed: int = 42) -> dict:
    """Generate realistic seasonal farm conditions for a given day."""
    rng = np.random.default_rng(seed + day_of_year)

    # Temperature: peaks mid-year
    t_mean = 25 + 8 * np.sin(2 * np.pi * (day_of_year - 80) / 365)
    temperature = float(rng.normal(t_mean, 3))
    humidity    = float(np.clip(rng.normal(65, 15), 20, 100))
    rainfall    = float(np.clip(rng.exponential(4), 0, 60))

    # Nutrient depletion over season
    depletion  = day_of_year / 365.0
    soil_N     = float(np.clip(rng.normal(160 - 60 * depletion, 20), 50, 200))
    soil_P     = float(np.clip(rng.normal(35  - 15 * depletion, 8),  5, 80))
    soil_K     = float(np.clip(rng.normal(210 - 80 * depletion, 30), 80, 300))
    soil_pH    = float(np.clip(rng.normal(6.5, 0.3), 5.5, 7.5))

    dsi   = float(np.clip(rng.beta(1.5 + 2 * depletion, 5), 0, 1))
    pest  = float(np.clip(rng.beta(1 + day_of_year / 100, 8), 0, 1))
    cnn   = "pest" if pest > 0.55 else "stressed" if dsi > 0.5 else "healthy"
    lstm  = float(np.clip(1.0 - 0.4 * dsi - 0.3 * pest, 0.1, 1.0))

    return {
        "temperature": round(temperature, 1),
        "humidity":    round(humidity, 1),
        "rainfall":    round(rainfall, 1),
        "soil_N":      round(soil_N, 1),
        "soil_P":      round(soil_P, 1),
        "soil_K":      round(soil_K, 1),
        "soil_pH":     round(soil_pH, 2),
        "drought_stress_index": round(dsi, 3),
        "pest_pressure":        round(pest, 3),
        "cnn_status":           cnn,
        "lstm_health_score":    round(lstm, 3),
    }


def _compute_yield(
    base_yield:     float,
    actions_taken:  list[dict],
    conditions_log: list[dict],
) -> float:
    """
    Compute final yield based on actions taken during the season.
    Each intervention adds a yield improvement factor.
    """
    total_days  = len(conditions_log)
    avg_dsi     = np.mean([c["drought_stress_index"] for c in conditions_log])
    avg_pest    = np.mean([c["pest_pressure"]         for c in conditions_log])
    avg_N       = np.mean([c["soil_N"]                for c in conditions_log])

    # Count interventions
    n_irrigate  = sum(1 for a in actions_taken if a["action_type"] == "irrigate")
    n_fertilize = sum(1 for a in actions_taken if a["action_type"] == "fertilize")
    n_pest_ctrl = sum(1 for a in actions_taken if a["action_type"] == "pest_control")

    # Base stress losses
    dsi_loss  = avg_dsi * 0.35
    pest_loss = avg_pest * 0.28
    nut_loss  = max(0, (150 - avg_N) / 150) * 0.20

    # Recovery factors from interventions
    irrig_gain  = min(n_irrigate  * 0.05, 0.20)
    fert_gain   = min(n_fertilize * 0.04, 0.15)
    pest_gain   = min(n_pest_ctrl * 0.06, 0.18)

    factor = 1.0 - dsi_loss - pest_loss - nut_loss + irrig_gain + fert_gain + pest_gain
    factor = float(np.clip(factor, 0.4, 1.3))
    return round(base_yield * factor, 1)


def run_simulation(
    farm_id:    int  = 1,
    crop_type:  str  = "Rice",
    soil_type:  str  = "Loamy",
    n_days:     int  = 365,
    week_step:  int  = 7,   # agent runs every 7 days
    auto_approve: bool = True,
    db_session = None,
) -> dict:
    """
    Run a full growing-season simulation.
    Returns a comprehensive report dict.
    """
    run_id     = str(uuid.uuid4())[:8]
    start_date = datetime(2024, 1, 1)
    end_date   = start_date + timedelta(days=n_days)
    base_yield = CROP_YIELD_BASE.get(crop_type, 3000)

    logger.info(f"Starting 1-year simulation | run_id={run_id} | Farm={farm_id} | Crop={crop_type}")

    conditions_log: list[dict] = []
    actions_log:    list[dict] = []
    weekly_report:  list[dict] = []

    # ── Close DB session import ───────────────────────────────
    from src.db import SessionLocal, SimulationRun, init_db

    if db_session is None:
        init_db()
        db_session = SessionLocal()
        _close_session = True
    else:
        _close_session = False

    # ── Week-by-week simulation ───────────────────────────────
    for week_start in range(0, n_days, week_step):
        day     = week_start + week_step // 2
        doy     = (start_date + timedelta(days=day)).timetuple().tm_yday
        conds   = _seasonal_conditions(doy, seed=farm_id * 7 + doy)

        conditions_log.append(conds)
        farm_context = {
            "farm_id":    farm_id,
            "crop_type":  crop_type,
            "soil_type":  soil_type,
            "auto_approve": auto_approve,
            **conds,
        }

        from src.agentic.agent_orchestrator import SmartAgriAgent
        agent = SmartAgriAgent(
            session_id   = f"{run_id}-week{week_start//week_step}",
            farm_context = farm_context,
            db_session   = db_session,
            max_steps    = 1,
            auto_approve = auto_approve,
        )
        result = agent.run()

        for a in result["actions"]:
            actions_log.append({
                "week":        week_start // week_step,
                "day":         day,
                "action_type": a.action_type,
                "status":      a.status,
            })

        weekly_report.append({
            "week":        week_start // week_step + 1,
            "day_of_year": doy,
            "conditions":  conds,
            "n_actions":   len(result["actions"]),
            "advice_excerpt": result["advice"][:200],
        })

        if (week_start // week_step + 1) % 4 == 0:
            logger.info(
                f"  Week {week_start//week_step + 1}/52 | "
                f"N={conds['soil_N']:.0f}ppm | "
                f"DSI={conds['drought_stress_index']:.2f} | "
                f"Actions: {len(actions_log)}"
            )

    # ── Compute yield outcomes ────────────────────────────────
    initial_yield = round(base_yield * 0.65, 1)  # without any intervention
    final_yield   = _compute_yield(base_yield, actions_log, conditions_log)
    delta_pct     = round((final_yield - initial_yield) / initial_yield * 100, 2)

    report = {
        "run_id":          run_id,
        "farm_id":         farm_id,
        "crop_type":       crop_type,
        "start_date":      start_date.strftime("%Y-%m-%d"),
        "end_date":        end_date.strftime("%Y-%m-%d"),
        "initial_yield_kgha":   initial_yield,
        "final_yield_kgha":     final_yield,
        "yield_improvement_pct":delta_pct,
        "total_actions":        len(actions_log),
        "action_breakdown":     _count_actions(actions_log),
        "weekly_summary":       weekly_report,
        "conditions_summary": {
            "avg_drought_stress": round(float(np.mean([c["drought_stress_index"] for c in conditions_log])), 3),
            "avg_pest_pressure":  round(float(np.mean([c["pest_pressure"]         for c in conditions_log])), 3),
            "avg_soil_N":         round(float(np.mean([c["soil_N"]                for c in conditions_log])), 1),
        },
    }

    # ── Save to DB ────────────────────────────────────────────
    sim_record = SimulationRun(
        run_id          = run_id,
        farm_id         = farm_id,
        crop_type       = crop_type,
        start_date      = start_date.strftime("%Y-%m-%d"),
        end_date        = end_date.strftime("%Y-%m-%d"),
        initial_yield   = initial_yield,
        final_yield     = final_yield,
        yield_delta_pct = delta_pct,
        total_actions   = len(actions_log),
    )
    sim_record.set_report(report)
    try:
        db_session.add(sim_record)
        db_session.commit()
    except Exception as exc:
        logger.warning(f"DB save failed: {exc}")
        db_session.rollback()

    # ── Save report to docs/ ──────────────────────────────────
    report_path = DOCS / f"simulation_report_{run_id}.json"
    report_path.write_text(json.dumps(report, indent=2))

    logger.success(
        f"\n{'='*55}\n"
        f"  Simulation Complete – Run ID: {run_id}\n"
        f"  Crop: {crop_type} | Farm: {farm_id}\n"
        f"  Initial Yield : {initial_yield:,.0f} kg/ha\n"
        f"  Final Yield   : {final_yield:,.0f} kg/ha\n"
        f"  Improvement   : {delta_pct:+.2f}%\n"
        f"  Total Actions : {len(actions_log)}\n"
        f"  Report saved  : {report_path}\n"
        f"{'='*55}"
    )

    if _close_session:
        db_session.close()

    return report


def _count_actions(actions: list[dict]) -> dict:
    counts: dict[str, int] = {}
    for a in actions:
        counts[a["action_type"]] = counts.get(a["action_type"], 0) + 1
    return counts


if __name__ == "__main__":
    report = run_simulation(farm_id=1, crop_type="Rice")
    print(json.dumps({
        k: v for k, v in report.items() if k != "weekly_summary"
    }, indent=2))
