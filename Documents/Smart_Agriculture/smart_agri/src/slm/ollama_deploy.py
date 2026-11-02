"""
src/slm/ollama_deploy.py
────────────────────────────────────────────────────────────────
Phase 3 – Ollama deployment and query interface for the
           fine-tuned Smart Agriculture Phi-3 model.

Requires:
  • Ollama running locally: `ollama serve`
  • Model registered: `ollama create smart-agri-phi3 -f models/quantized/Modelfile`

Usage:
    from src.slm.ollama_deploy import get_farming_advice
    advice = get_farming_advice(farm_context)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import httpx
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_fixed

ROOT = Path(__file__).resolve().parents[2]

OLLAMA_BASE    = "http://localhost:11434"
OLLAMA_MODEL   = "smart-agri-phi3"
TIMEOUT_SECS   = 60
MAX_RETRIES    = 3


# ── Client ────────────────────────────────────────────────────

def _build_prompt(farm_context: dict) -> str:
    """Format the farm context into a structured prompt."""
    return (
        f"Farm ID: {farm_context.get('farm_id', 'N/A')} | "
        f"Crop: {farm_context.get('crop_type', 'Unknown')} | "
        f"Temp: {farm_context.get('temperature', '?')}°C | "
        f"Humidity: {farm_context.get('humidity', '?')}% | "
        f"Rainfall: {farm_context.get('rainfall', '?')}mm | "
        f"Soil N: {farm_context.get('soil_N', '?')} ppm | "
        f"Soil P: {farm_context.get('soil_P', '?')} ppm | "
        f"Soil K: {farm_context.get('soil_K', '?')} ppm | "
        f"Soil pH: {farm_context.get('soil_pH', '?')} | "
        f"Drought Stress Index: {farm_context.get('drought_stress_index', '?')} | "
        f"Pest Pressure: {farm_context.get('pest_pressure', '?')} | "
        f"CNN Status: {farm_context.get('cnn_status', 'N/A')} | "
        f"LSTM Health Score: {farm_context.get('lstm_health_score', 'N/A')} | "
        f"NLP Alert: {farm_context.get('nlp_alert', 'Normal_Update')}\n\n"
        "Provide a detailed farming action plan."
    )


@retry(stop=stop_after_attempt(MAX_RETRIES), wait=wait_fixed(2))
def query_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    """
    Query Ollama with the given prompt. Returns the text response.
    Retries up to MAX_RETRIES times on connection errors.
    """
    payload = {
        "model":  model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.3,
            "top_p":       0.85,
            "num_ctx":     4096,
        },
    }
    with httpx.Client(timeout=TIMEOUT_SECS) as client:
        resp = client.post(f"{OLLAMA_BASE}/api/generate", json=payload)
        resp.raise_for_status()
        return resp.json()["response"]


def get_farming_advice(
    farm_context: dict,
    model:        str = OLLAMA_MODEL,
    fallback:     bool = True,
) -> str:
    """
    Get actionable farming advice from the SLM for the given farm context.

    Args:
        farm_context: dict with farm sensor data and NLP results
        model:        Ollama model name
        fallback:     If True, return rule-based advice on failure

    Returns:
        Advice string from the SLM (or fallback rule-based advice)
    """
    prompt = _build_prompt(farm_context)

    try:
        advice = query_ollama(prompt, model=model)
        logger.info("SLM advice generated successfully.")
        return advice

    except httpx.ConnectError:
        logger.warning("Ollama not running. Start with: ollama serve")
        if fallback:
            return _rule_based_advice(farm_context)
        raise

    except Exception as exc:
        logger.error(f"SLM query failed: {exc}")
        if fallback:
            return _rule_based_advice(farm_context)
        raise


def list_ollama_models() -> list[str]:
    """List all models available in local Ollama instance."""
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.get(f"{OLLAMA_BASE}/api/tags")
            resp.raise_for_status()
            models = resp.json().get("models", [])
            return [m["name"] for m in models]
    except Exception as exc:
        logger.warning(f"Could not list Ollama models: {exc}")
        return []


def check_model_available(model: str = OLLAMA_MODEL) -> bool:
    """Check if the specified model is available in Ollama."""
    return model in list_ollama_models()


def register_model(
    modelfile_path: Optional[Path] = None,
    model_name: str = OLLAMA_MODEL,
) -> bool:
    """
    Register the model with Ollama using the Modelfile.
    Returns True on success.
    """
    mf = modelfile_path or (ROOT / "models" / "quantized" / "Modelfile")
    if not mf.exists():
        logger.error(f"Modelfile not found: {mf}")
        return False
    import subprocess
    cmd = ["ollama", "create", model_name, "-f", str(mf)]
    logger.info(f"Registering model: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        logger.success(f"Model '{model_name}' registered successfully.")
        return True
    else:
        logger.error(f"Model registration failed: {result.stderr}")
        return False


# ── Rule-based fallback ───────────────────────────────────────

def _rule_based_advice(ctx: dict) -> str:
    """Generate structured rule-based advice when SLM is unavailable."""
    advice_parts = [
        f"[Rule-Based Advisory] Farm {ctx.get('farm_id')} | {ctx.get('crop_type', 'Crop')}\n"
    ]
    dsi   = ctx.get("drought_stress_index", 0)
    pest  = ctx.get("pest_pressure", 0)
    soil_n = ctx.get("soil_N", 150)
    cnn   = ctx.get("cnn_status", "healthy")

    if dsi > 0.5:
        advice_parts.append(
            f"1. IRRIGATION REQUIRED: Drought Stress Index is {dsi:.2f} (critical). "
            "Apply 30-40mm irrigation within 24 hours."
        )
    else:
        advice_parts.append("1. Irrigation: Current moisture levels adequate.")

    if soil_n < 100:
        advice_parts.append(
            f"2. FERTILIZATION: Soil nitrogen critically low ({soil_n:.0f} ppm). "
            "Apply Urea 80 kg/ha immediately."
        )
    elif soil_n < 130:
        advice_parts.append(
            f"2. FERTILIZATION: Soil nitrogen slightly low ({soil_n:.0f} ppm). "
            "Schedule top-dressing within 1 week."
        )
    else:
        advice_parts.append(f"2. Nutrition: Nitrogen levels adequate ({soil_n:.0f} ppm).")

    if pest > 0.4 or cnn == "pest":
        advice_parts.append(
            f"3. PEST CONTROL URGENT: Pest pressure {pest:.2f} + CNN confirms pest damage. "
            "Apply neem oil (3%) foliar spray today."
        )
    elif pest > 0.2:
        advice_parts.append(
            f"3. Pest Monitoring: Elevated pest pressure ({pest:.2f}). "
            "Increase scouting to daily checks."
        )
    else:
        advice_parts.append("3. Pest: No significant threat detected.")

    if cnn == "stressed":
        advice_parts.append(
            "4. CANOPY STRESS: CNN analysis shows stressed canopy. "
            "Check for combined heat/drought/nutrient stress factors."
        )

    advice_parts.append(
        "\nNext review: 48 hours. Log all interventions in farm management system."
    )
    return "\n".join(advice_parts)


# ── Entry point ───────────────────────────────────────────────

if __name__ == "__main__":
    sample_context = {
        "farm_id":              5,
        "crop_type":            "Rice",
        "temperature":          34.0,
        "humidity":             82.0,
        "rainfall":             1.5,
        "soil_N":               95.0,
        "soil_P":               28.0,
        "soil_K":               185.0,
        "soil_pH":              6.2,
        "drought_stress_index": 0.68,
        "pest_pressure":        0.15,
        "cnn_status":           "stressed",
        "lstm_health_score":    0.45,
        "nlp_alert":            "Nutrient_Deficiency",
    }

    if check_model_available():
        advice = get_farming_advice(sample_context)
    else:
        logger.warning("Ollama model not available. Using rule-based fallback.")
        advice = _rule_based_advice(sample_context)

    print("\n" + "="*60)
    print("FARMING ADVICE")
    print("="*60)
    print(advice)
