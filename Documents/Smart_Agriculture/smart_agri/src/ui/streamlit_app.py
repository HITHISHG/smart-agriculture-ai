"""
src/ui/streamlit_app.py
────────────────────────────────────────────────────────────────
Smart Agriculture – Tanglish Streamlit Multi-Tab UI
(Tamil words in English script + English mixed)

Tabs:
  1. Dashboard     – velai nilai + vivarangal
  2. ML Kanipu     – sensor input → vilaichal kanipu + SHAP
  3. LSTM Munnerivu – 90-naal vaanam → time-series munnerivu
  4. CNN Varuppadu – padathil porul nilai
  5. NLP Aaivu     – velai report text → entities + vagai
  6. AI Aalosar    – SLM-powered vivasaay aalosamani
  7. Agent Kaduppu – agent trigger + anumadhi
  8. Varalaru       – kanipu & simulation varalaru
  9. Simulation    – 1-varusham suyamaka odukku

Run:
    streamlit run src/ui/streamlit_app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

API_BASE = "http://localhost:8000"

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Nanmai Vivasaayam AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
  .metric-card {
    background: linear-gradient(135deg,#1a472a,#2d6a4f);
    padding:18px; border-radius:12px; color:white;
    text-align:center; margin:4px;
  }
  .metric-card h2 { font-size:2rem; margin:0; }
  .metric-card p  { margin:0; font-size:0.85rem; opacity:0.85; }
  .stTabs [data-baseweb="tab-list"] {
    gap:8px; background:#f0f4f0; border-radius:8px; padding:4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius:6px; padding:6px 16px;
    font-weight:600; color:#2d6a4f;
  }
  .stTabs [aria-selected="true"] { background:#2d6a4f; color:white; }
  .advice-box {
    background:#f0f9f0; border-left:4px solid #2d6a4f;
    padding:16px; border-radius:8px; font-family:monospace;
    white-space:pre-wrap; font-size:0.9rem;
  }
  .rec-card {
    background: linear-gradient(145deg, #ffffff, #f7fdf8);
    border: 1.5px solid #b7e4c7; border-radius: 16px;
    padding: 24px 28px; margin-top: 20px;
    box-shadow: 0 4px 20px rgba(45,106,79,0.12);
    font-family: 'Segoe UI', sans-serif;
  }
  .rec-card-header { display:flex; align-items:center; gap:12px; margin-bottom:18px; }
  .rec-card-header .rec-icon { font-size:2.2rem; line-height:1; }
  .rec-card-header .rec-title { font-size:1.25rem; font-weight:700; color:#1a472a; margin:0; }
  .rec-card-header .rec-subtitle { font-size:0.8rem; color:#52796f; margin:0; }
  .rec-badge {
    display:inline-block; padding:3px 12px; border-radius:20px;
    font-size:0.75rem; font-weight:700; letter-spacing:0.5px;
    margin-left:10px; vertical-align:middle;
  }
  .badge-critical { background:#fde8e8; color:#c0392b; border:1px solid #e57373; }
  .badge-warning  { background:#fff8e1; color:#e65100; border:1px solid #ffb74d; }
  .badge-good     { background:#e8f5e9; color:#2e7d32; border:1px solid #81c784; }
  .badge-info     { background:#e3f2fd; color:#1565c0; border:1px solid #64b5f6; }
  .rec-section-title {
    font-size:0.78rem; font-weight:700; text-transform:uppercase;
    letter-spacing:1px; color:#52796f; margin:14px 0 8px;
  }
  .rec-action-item {
    display:flex; align-items:flex-start; gap:10px;
    background:#f0faf2; border-radius:8px;
    padding:10px 14px; margin-bottom:8px; border-left:3px solid #52b788;
  }
  .rec-action-item .action-icon { font-size:1.1rem; min-width:22px; }
  .rec-action-item .action-text { font-size:0.88rem; color:#1b4332; line-height:1.5; }
  .rec-action-item .action-text strong { color:#1a472a; }
  .rec-action-urgent { border-left:3px solid #e53935; background:#fff5f5; }
  .rec-action-urgent .action-text { color:#7f0000; }
  .rec-action-warn { border-left:3px solid #fb8c00; background:#fffde7; }
  .rec-action-warn .action-text { color:#6d3200; }
  .rec-bar-wrap { background:#e9f5ec; border-radius:20px; height:10px; width:100%; overflow:hidden; margin:4px 0 10px; }
  .rec-bar-fill { height:10px; border-radius:20px; }
  .rec-stat-row { display:flex; gap:10px; flex-wrap:wrap; margin-bottom:12px; }
  .rec-stat-chip {
    background:#d8f3dc; border-radius:8px; padding:6px 14px;
    font-size:0.8rem; color:#1b4332; border:1px solid #b7e4c7;
  }
  .rec-stat-chip span { font-weight:700; font-size:0.95rem; }
  .rec-divider { border:none; border-top:1px solid #d8edde; margin:14px 0; }
  .rec-footer { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-top:14px; }
  .rec-footer-model { font-size:0.72rem; color:#74c69d; background:#1b4332; padding:3px 10px; border-radius:20px; }
  .rec-footer-ts { font-size:0.72rem; color:#95a5a6; }
  .rec-confidence-label { font-size:0.78rem; color:#52796f; margin-bottom:2px; }
</style>
""", unsafe_allow_html=True)


# ── Recommendation Card helpers ───────────────────────────────

def _urgency_badge(level: str) -> str:
    mapping = {
        "critical": ("badge-critical", "🚨 AAPATTHU"),
        "warning":  ("badge-warning",  "⚠️ எச்சரிக்கை"),
        "good":     ("badge-good",     "✅ NANMAIYAANA"),
        "info":     ("badge-info",     "ℹ️ THAKAVAL"),
    }
    css, label = mapping.get(level.lower(), ("badge-info", level.upper()))
    return f'<span class="rec-badge {css}">{label}</span>'


def _confidence_bar(value: float, color: str = "#52b788") -> str:
    pct = int(value * 100)
    return (
        f'<div class="rec-confidence-label">Nambikkai Alavu (Confidence): {pct}%</div>'
        f'<div class="rec-bar-wrap">'
        f'<div class="rec-bar-fill" style="width:{pct}%;background:{color};"></div>'
        f'</div>'
    )


def _action_item_html(icon: str, title: str, detail: str, style: str = "") -> str:
    css = f"rec-action-item {style}".strip()
    return (
        f'<div class="{css}">'
        f'  <div class="action-icon">{icon}</div>'
        f'  <div class="action-text"><strong>{title}</strong><br>{detail}</div>'
        f'</div>'
    )


def render_recommendation_card(
    *,
    title: str,
    subtitle: str,
    urgency: str,
    predicted_yield: float | None = None,
    confidence: float | None = None,
    crop_type: str = "",
    farm_id: int | None = None,
    actions: list[dict] | None = None,
    stats: list[dict] | None = None,
    advice_text: str = "",
    model_name: str = "Smart Agri AI",
    timestamp: str = "",
) -> None:
    import datetime as _dt
    ts = timestamp or _dt.datetime.now().strftime("%d %b %Y, %H:%M")
    icon_map = {"critical": "🚨", "warning": "⚠️", "good": "🌱", "info": "🤖"}
    header_icon = icon_map.get(urgency.lower(), "🌾")
    badge_html  = _urgency_badge(urgency)

    header = (
        f'<div class="rec-card-header">'
        f'  <div class="rec-icon">{header_icon}</div>'
        f'  <div>'
        f'    <p class="rec-title">{title}{badge_html}</p>'
        f'    <p class="rec-subtitle">{subtitle}</p>'
        f'  </div>'
        f'</div>'
    )

    yield_block = ""
    if predicted_yield is not None:
        yield_block = (
            f'<div class="rec-section-title">📊 Munnermiyaana Vilaichal (Predicted Yield)</div>'
            f'<div class="rec-stat-row">'
            f'<div class="rec-stat-chip" style="background:#1b4332;color:#d8f3dc;border-color:#2d6a4f;">'
            f'<span>{predicted_yield:,.0f}</span> kg/ha'
            f'</div></div>'
        )

    conf_block = ""
    if confidence is not None:
        bar_color = (
            "#52b788" if urgency == "good" else
            "#fb8c00" if urgency == "warning" else
            "#e53935" if urgency == "critical" else "#64b5f6"
        )
        conf_block = _confidence_bar(confidence, bar_color)

    stats_html = ""
    if stats:
        chips = "".join(
            f'<div class="rec-stat-chip">{s["label"]}: <span>{s["value"]}</span></div>'
            for s in stats
        )
        stats_html = (
            f'<div class="rec-section-title">📋 Tharai Nilaimai (Field Snapshot)</div>'
            f'<div class="rec-stat-row">{chips}</div>'
        )

    actions_html = ""
    if actions:
        items = "".join(
            _action_item_html(a.get("icon", "📌"), a.get("title", "Nadavadigai"),
                              a.get("detail", ""), a.get("style", ""))
            for a in actions
        )
        actions_html = (
            f'<div class="rec-section-title">✅ Paariksikka Vendum Nadavadigaigal (Recommended Actions)</div>'
            f'{items}'
        )

    advice_block = ""
    if advice_text:
        safe = advice_text.replace("<", "&lt;").replace(">", "&gt;")
        advice_block = (
            f'<div class="rec-section-title">💡 AI Aalocanai (AI Insight)</div>'
            f'<div class="advice-box" style="margin:0;">{safe}</div>'
        )

    farm_info = f"Tharai #{farm_id} · {crop_type}" if farm_id and crop_type else (crop_type or "")
    footer = (
        f'<hr class="rec-divider">'
        f'<div class="rec-footer">'
        f'  <span class="rec-footer-model">🤖 {model_name}</span>'
        f'  <span class="rec-footer-ts">🕒 {ts}{" · " + farm_info if farm_info else ""}</span>'
        f'</div>'
    )

    card_html = (
        f'<div class="rec-card">{header}{yield_block}{conf_block}'
        f'{stats_html}<hr class="rec-divider">{actions_html}{advice_block}{footer}</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


# ── HTTP helpers ──────────────────────────────────────────────

def _api_post(endpoint: str, payload: dict) -> dict | None:
    try:
        import httpx
        r = httpx.post(f"{API_BASE}{endpoint}", json=payload, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API pizhai (error): {exc}")
        return None


def _api_get(endpoint: str) -> dict | None:
    try:
        import httpx
        r = httpx.get(f"{API_BASE}{endpoint}", timeout=20)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        st.error(f"API pizhai (error): {exc}")
        return None


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/emoji/96/seedling.png", width=70)
    st.title("🌾 Nanmai Vivasaayam AI")
    st.markdown("**Vilaichal Munnerivu Mandram**")
    st.divider()
    st.markdown("**API Nilai (API Status)**")
    try:
        import httpx
        r = httpx.get(f"{API_BASE}/health", timeout=3)
        if r.status_code == 200:
            st.success("✅ API Iyal (Online)")
        else:
            st.warning("⚠️ API Kuppamaana Nilai (Degraded)")
    except Exception:
        st.error("❌ API Illai (Offline)")
        st.caption("Thudangu: `uvicorn src.api.fastapi_app:app --reload`")
    st.divider()
    farm_id   = st.number_input("Tharai ID (Farm ID)", 1, 50, 1)
    crop_list = ["Rice","Wheat","Maize","Sugarcane","Cotton",
                 "Soybean","Tomato","Potato","Barley","Millet"]
    crop_type = st.selectbox("Panir Vagai (Crop Type)", crop_list)
    soil_list = ["Sandy","Loamy","Clay","Silty","Peaty"]
    soil_type = st.selectbox("Mann Vagai (Soil Type)", soil_list)
    st.divider()
    st.caption("Nanmai Vivasaayam AI v1.0 | Tamizh + English")


# ── Tabs ──────────────────────────────────────────────────────
tabs = st.tabs([
    "📊 Muzhakkam",           # Dashboard
    "🌱 ML Kanipu",           # ML Predict
    "📈 LSTM Munnerivu",      # LSTM Forecast
    "🖼️ CNN Varuppadu",       # CNN Classify
    "📝 NLP Aaivu",           # NLP Analyzer
    "🤖 AI Aalosar",          # AI Advisor
    "⚙️ Agent Kaduppu",       # Agent Control
    "📋 Varalaru",            # History
    "🔄 Simulation",          # Simulation
])

(tab_dashboard, tab_ml, tab_lstm, tab_cnn,
 tab_nlp, tab_advisor, tab_agent, tab_history, tab_sim) = tabs


# ════════════════════════════════════════════════════════════
# TAB 1 – MUZHAKKAM (DASHBOARD)
# ════════════════════════════════════════════════════════════
with tab_dashboard:
    st.header("🌾 Nanmai Vivasaayam — Muzhakkam (Dashboard)")
    st.caption("Ungal vivasaaya tharai pattri muzhuvatha thakaval ingu kaanaalam.")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown('<div class="metric-card"><h2>50</h2><p>Tharaigal (Active Farms)</p></div>',
                unsafe_allow_html=True)
    c2.markdown('<div class="metric-card"><h2>10</h2><p>Panir Vagaigal (Crop Types)</p></div>',
                unsafe_allow_html=True)
    c3.markdown('<div class="metric-card"><h2>5</h2><p>AI Modalgal (AI Models)</p></div>',
                unsafe_allow_html=True)
    c4.markdown('<div class="metric-card"><h2>3</h2><p>Indru Nadavadigaigal (Actions Today)</p></div>',
                unsafe_allow_html=True)
    st.divider()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Panir Vagaigal — Saragasa Vilaichal (Simulated Avg Yield)")
        crop_yields = {
            "Arisi (Rice)": 3500, "Gothumai (Wheat)": 3000,
            "Cholam (Maize)": 5000, "Karumbu (Sugarcane)": 60000,
            "Panju (Cotton)": 1800, "Soya": 2500,
            "Thakkali (Tomato)": 30000, "Urulaikizhangu (Potato)": 25000,
            "Barley": 2800, "Kambu (Millet)": 2000,
        }
        fig = px.bar(
            x=list(crop_yields.keys()), y=list(crop_yields.values()),
            labels={"x": "Panir Vagai", "y": "Saragasa Vilaichal (kg/ha)"},
            color=list(crop_yields.values()), color_continuous_scale="Greens",
            title="Panir Vagaigal — Saragasa Vilaichal (kg/ha)"
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Vattam Alavu — DSI Pirivinam (Drought Stress Distribution)")
        np.random.seed(42)
        dsi_data = np.random.beta(1.5, 5, 500)
        fig2 = px.histogram(
            x=dsi_data, nbins=30,
            labels={"x": "Vattam Alavu (DSI)", "y": "Ellai (Count)"},
            title="DSI Pirivinam — Ellaa Tharaigalilum",
            color_discrete_sequence=["#2d6a4f"]
        )
        fig2.add_vline(x=0.5, line_dash="dash", line_color="red",
                       annotation_text="Aapatthu Ellai (Critical Threshold)")
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Maadha Vilaichal Varalaru — Maadiri Tharai (Monthly Yield Trend)")
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    np.random.seed(7)
    yields_monthly = 3200 + np.random.normal(0, 300, 12)
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=months, y=yields_monthly, mode="lines+markers",
        line=dict(color="#2d6a4f", width=3),
        fill="tozeroy", fillcolor="rgba(45,106,79,0.1)",
        name="Vilaichal (kg/ha)"
    ))
    fig3.update_layout(
        title="Maadha Vilaichal Varalaru", yaxis_title="Vilaichal (kg/ha)", height=300
    )
    st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 2 – ML KANIPU (ML PREDICTION)
# ════════════════════════════════════════════════════════════
with tab_ml:
    st.header("🌱 ML Vilaichal Kanipu (Crop Yield Prediction)")
    st.caption("Random Forest · XGBoost · LightGBM | Optuna Serithu Sariyaakkam | SHAP Vilakkam")

    col1, col2, col3 = st.columns(3)
    with col1:
        temperature = st.slider("Veli Veppanilai (°C)", -5.0, 50.0, 29.0, 0.5)
        humidity    = st.slider("Orapam (%)", 10.0, 100.0, 70.0, 1.0)
        rainfall    = st.slider("Mazhai (mm/naal)", 0.0, 80.0, 6.0, 0.5)
    with col2:
        soil_pH = st.slider("Mann pH", 4.0, 9.0, 6.5, 0.1)
        soil_N  = st.slider("Mann N (ppm)", 30.0, 300.0, 150.0, 5.0)
        soil_P  = st.slider("Mann P (ppm)", 5.0, 90.0, 32.0, 1.0)
    with col3:
        soil_K  = st.slider("Mann K (ppm)", 50.0, 500.0, 200.0, 10.0)
        pest_p  = st.slider("Paachi Azhutham (Pest Pressure)", 0.0, 1.0, 0.1, 0.01)
        dsi     = st.slider("Vattam Alavu (DSI)", 0.0, 1.0, 0.2, 0.01)

    model_choice = st.radio(
        "Model Theru (Select Model)", ["best", "rf", "xgb", "lgbm"], horizontal=True
    )

    if st.button("🔮 Vilaichal Kanippu (Predict Yield)", type="primary", key="ml_predict"):
        with st.spinner("Kanippidu… (Predicting…)"):
            payload = {
                "farm_id": int(farm_id), "crop_type": crop_type, "soil_type": soil_type,
                "temperature": temperature, "humidity": humidity, "rainfall": rainfall,
                "soil_pH": soil_pH, "soil_N": soil_N, "soil_P": soil_P, "soil_K": soil_K,
                "pest_pressure": pest_p, "drought_stress_index": dsi,
                "model_name": model_choice,
            }
            result = _api_post("/api/v1/predict/ml", payload)

        if result:
            pred = result["predicted_yield"]
            ci   = result["confidence_interval"]
            conf = result.get("confidence", 0.85)
            _baselines = {
                "Rice": 3500, "Wheat": 3000, "Maize": 5000, "Sugarcane": 60000,
                "Cotton": 1800, "Soybean": 2500, "Tomato": 30000, "Potato": 25000,
                "Barley": 2800, "Millet": 2000,
            }
            _base  = _baselines.get(crop_type, 3000)
            _ratio = pred / _base
            if _ratio < 0.65:
                _urgency = "critical"
                _msg = "Vilaichal romba kammi — Udanadi nadavadigai thevai! (Critically low — Immediate action needed!)"
            elif _ratio < 0.85:
                _urgency = "warning"
                _msg = "Vilaichal saragasathirkku keezhey — Sariyaakka vendum. (Below optimal — Corrections needed.)"
            else:
                _urgency = "good"
                _msg = "Vilaichal nanmaiyaana nilai — Thodarndu seyyungal. (Healthy range — Continue current practices.)"

            _actions = []
            if dsi > 0.5:
                _actions.append({
                    "icon": "💧", "style": "rec-action-urgent",
                    "title": "Neer Paaychchi Seythidu (Activate Irrigation)",
                    "detail": f"Vattam Alavu (DSI) = {dsi:.2f}. Thulippuneer paaychchi schedule seyyungal — 7 naalukku 60% field capacity."
                })
            if pest_p > 0.3:
                _actions.append({
                    "icon": "🐛", "style": "rec-action-urgent",
                    "title": "Paachi Karuppu — Udanadi (Urgent Pest Control)",
                    "detail": f"Paachi azhutham = {pest_p:.2f}. 48 manikku ullil neem oil 3% spray seyyungal. Pheromone beg vacchungal."
                })
            if soil_N < 100:
                _actions.append({
                    "icon": "🧪", "style": "rec-action-warn",
                    "title": "Nadarasambu Kodu (Add Nitrogen)",
                    "detail": f"Mann N = {soil_N:.0f} ppm (kammi). Urea @ 40 kg/ha split dose seyyungal. 10 naalil maarukka seyyungal."
                })
            if soil_K < 150:
                _actions.append({
                    "icon": "🌿", "style": "rec-action-warn",
                    "title": "Potassium Seri Seyyungal (Potassium Amendment)",
                    "detail": f"Mann K = {soil_K:.0f} ppm. MOP @ 25 kg/ha seyyungal. Apply-ku pinbu adhigama neer veykaateenga."
                })
            if soil_pH < 5.5 or soil_pH > 7.5:
                _actions.append({
                    "icon": "⚗️", "style": "rec-action-warn",
                    "title": "pH Sariyaakku (pH Correction)",
                    "detail": f"Mann pH = {soil_pH:.1f}. "
                              f"{'Lime @ 500 kg/ha podu (pH ezhuppa).' if soil_pH < 5.5 else 'Gypsum @ 250 kg/ha podu (pH kuraikka).'}"
                })
            if not _actions:
                _actions.append({
                    "icon": "✅", "style": "",
                    "title": "Ellam Sari Irukku (All Parameters Optimal)",
                    "detail": "Sariyaakka nadavadigai ethuvum thevai illai. Vaara kana kaatchi seyyungal."
                })

            render_recommendation_card(
                title=f"Vilaichal Kanipu — {crop_type}",
                subtitle=_msg,
                urgency=_urgency,
                predicted_yield=pred,
                confidence=conf,
                crop_type=crop_type,
                farm_id=int(farm_id),
                actions=_actions,
                stats=[
                    {"label": "90% CI",     "value": f"{ci[0]:,.0f} – {ci[1]:,.0f} kg/ha"},
                    {"label": "Modal",      "value": result["model_used"]},
                    {"label": "Aadhaaram",  "value": f"{_base:,} kg/ha"},
                    {"label": "Vithyasam",  "value": f"{(_ratio - 1) * 100:+.1f}%"},
                    {"label": "DSI",        "value": f"{dsi:.2f}"},
                    {"label": "Paachi",     "value": f"{pest_p:.2f}"},
                ],
                model_name=f"ML Ensemble · {result['model_used']}",
            )

            shap = result.get("shap_top5", {})
            if shap:
                st.subheader("SHAP Munnilai Munnokkam (Feature Importance) — Top 5")
                shap_df = pd.DataFrame(
                    list(shap.items()), columns=["Munnilai (Feature)", "SHAP Mathi"]
                ).sort_values("SHAP Mathi", key=abs, ascending=True)
                fig = px.bar(
                    shap_df, x="SHAP Mathi", y="Munnilai (Feature)", orientation="h",
                    color="SHAP Mathi", color_continuous_scale="RdYlGn",
                    title="SHAP — Kaanippu Melaana Thaakkanam"
                )
                st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 3 – LSTM MUNNERIVU
# ════════════════════════════════════════════════════════════
with tab_lstm:
    st.header("📈 LSTM Kaala Thodarchchi Munnerivu (Time-Series Forecast)")
    st.caption("Iruputra LSTM + Pala Thalai Korvai (Multi-Head Attention) | 90-naal Vaanam Thodarchchi")

    st.info(
        "Ithan modal 90 thodarndu vaana naalkal thakaval uyarppaduthum. "
        "Keezhey 'Simulate' thanga button anukkavum athava manually input seyyavum."
    )
    use_sim = st.toggle("90-naal simulate seyyungal (Use simulated sequence)", value=True)

    if use_sim:
        np.random.seed(int(farm_id))
        seq = []
        for d in range(90):
            doy = d + 1
            t_mean = 25 + 8 * np.sin(2 * np.pi * (doy - 80) / 365)
            seq.append({
                "t_min":      round(t_mean - np.random.uniform(4, 8), 1),
                "t_max":      round(t_mean + np.random.uniform(4, 8), 1),
                "t_mean":     round(t_mean, 1),
                "humidity":   round(max(20, min(100, np.random.normal(65, 12))), 1),
                "rainfall":   round(max(0, np.random.exponential(4)), 1),
                "solar_rad":  round(max(5, np.random.normal(18, 4)), 1),
                "wind_speed": round(max(0, np.random.normal(3, 1.5)), 1),
                "gdd":        round(max(0, t_mean - 10), 1),
            })

        df_seq = pd.DataFrame(seq)
        fig = px.line(
            df_seq, y=["t_min", "t_max", "t_mean"],
            title="Simulate Seyyapatta 90-naal Veppanilai Thodarchchi",
            labels={"index": "Naal", "value": "°C"}
        )
        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.bar(
            df_seq, y="rainfall",
            title="Simulate Seyyapatta Naalaan Mazhai (Daily Rainfall)",
            color="rainfall", color_continuous_scale="Blues",
            labels={"index": "Naal", "rainfall": "mm"}
        )
        st.plotly_chart(fig2, use_container_width=True)

        if st.button("🔮 Thodarchchi Munnerivu Kanippu", type="primary", key="lstm_predict"):
            with st.spinner("LSTM munnerivu odukku seyyappattidu… (Running inference…)"):
                result = _api_post("/api/v1/predict/lstm", {"farm_id": int(farm_id), "sequence": seq})
            if result:
                pred_lstm  = result["predicted_yield"]
                _base_lstm = {"Rice": 3500, "Wheat": 3000, "Maize": 5000, "Sugarcane": 60000,
                              "Cotton": 1800, "Soybean": 2500, "Tomato": 30000, "Potato": 25000,
                              "Barley": 2800, "Millet": 2000}.get(crop_type, 3000)
                _ratio_lstm = pred_lstm / _base_lstm
                _urg_lstm   = (
                    "good"     if _ratio_lstm >= 0.85 else
                    "warning"  if _ratio_lstm >= 0.65 else "critical"
                )
                render_recommendation_card(
                    title=f"LSTM Munnerivu — {crop_type}",
                    subtitle="90-naal kaala thodarchchi · Iruputra LSTM + Korvai",
                    urgency=_urg_lstm,
                    predicted_yield=pred_lstm,
                    confidence=result.get("confidence", 0.82),
                    crop_type=crop_type,
                    farm_id=int(farm_id),
                    stats=[
                        {"label": "Thodarchchi Naalkal", "value": f"{result['sequence_length']} naal"},
                        {"label": "Modal",               "value": result["model"]},
                        {"label": "Aadhaara Vithyasam",  "value": f"{(_ratio_lstm - 1) * 100:+.1f}%"},
                    ],
                    actions=[
                        {
                            "icon": "📅", "style": "",
                            "title": "Arivudai Araippu Thitta (Plan Harvest Window)",
                            "detail": (
                                f"Modal {pred_lstm:,.0f} kg/ha munnerivu seyyiradhu. "
                                "GDD ellai mudiyum munpu 2 vaaram araippu saadhanaangal theyyaarppaduthungal."
                            ),
                        },
                        {
                            "icon": "🌦️", "style": "",
                            "title": "Vaana Nilai Kaatchi (Monitor Weather)",
                            "detail": "Oru vaaram kuzhi puthiya vaana thakaval kidaikkum podhu munnerivu maarungal.",
                        },
                    ],
                    model_name=f"LSTM-Attention · {result['model']}",
                )


# ════════════════════════════════════════════════════════════
# TAB 4 – CNN VARUPPADU (CNN CLASSIFICATION)
# ════════════════════════════════════════════════════════════
with tab_cnn:
    st.header("🖼️ CNN Panir Arogya Varuppadu (Crop Health Classification)")
    st.caption("EfficientNet-B0 Maattra Kalvi (Transfer Learning) | Vagaigal: Nanmai · Azhutham · Paachi")

    uploaded = st.file_uploader(
        "Panir ilai / kattai padam upload seyyungal (Upload crop leaf / canopy image)",
        type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded:
        from PIL import Image as PILImage
        img = PILImage.open(uploaded)
        col_img, col_res = st.columns([1, 1])
        with col_img:
            st.image(img, caption=uploaded.name, use_column_width=True)

        if st.button("🔍 Padathil Varuppidu (Classify Image)", type="primary", key="cnn_predict"):
            with st.spinner("CNN moolam aaraaichchi seyyappattidu… (Running inference…)"):
                try:
                    import httpx
                    files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type)}
                    data  = {"farm_id": str(farm_id)}
                    r = httpx.post(
                        f"{API_BASE}/api/v1/predict/cnn",
                        files=files, data=data, timeout=30
                    )
                    result = r.json() if r.status_code == 200 else None
                except Exception as exc:
                    result = None
                    st.error(str(exc))

            if result:
                with col_res:
                    label = result["predicted_class"]
                    conf  = result["confidence"]
                    probs = result.get("probabilities", {})

                    _cnn_urgency = {
                        "healthy":  "good",
                        "stressed": "warning",
                        "pest":     "critical"
                    }.get(label, "info")

                    _cnn_actions_map = {
                        "healthy": [
                            {"icon": "✅", "title": "Nadavadigai Thevai Illai (No Action Required)",
                             "detail": "Panir ilai nanmaiyaana nilai. Vaara kana kaatchi thodarungal.", "style": ""}
                        ],
                        "stressed": [
                            {"icon": "💧", "title": "Neer Mariyadhai & Unavu Serithu Paaru",
                             "detail": "Manjal / pacha neeppu kaanapadugindrana. Mann orapam seri paarungal, foliar micronutrient spray seyyungal.",
                             "style": "rec-action-warn"},
                            {"icon": "🌡️", "title": "Veppanilai Azhutham Kaatchi",
                             "detail": "Veppanilai > 38°C aadhaal shade net / mulching pottungal.",
                             "style": "rec-action-warn"},
                        ],
                        "pest": [
                            {"icon": "🐛", "title": "Udanadi Paachi Karuppu (Immediate Pest Control)",
                             "detail": "Paachi sothu kaanapadugindrana. 24 manikku ullil contact insecticide spray seyyungal; pheromone traps pottungal.",
                             "style": "rec-action-urgent"},
                            {"icon": "🔍", "title": "Tharai Azhivaaippu (Field Scout)",
                             "detail": "Adutha panir vadaikaiyil paraviya thaduvungal. > 20% kaanippu aadhaal extension officer-kku thedi sollunga.",
                             "style": "rec-action-urgent"},
                        ],
                    }

                    render_recommendation_card(
                        title=f"Panir Arogya Nilai — {label.upper()}",
                        subtitle=f"EfficientNet-B0 padha varuppadu · {uploaded.name}",
                        urgency=_cnn_urgency,
                        confidence=conf,
                        crop_type=crop_type,
                        farm_id=int(farm_id),
                        actions=_cnn_actions_map.get(label, []),
                        stats=[
                            {"label": "Nanmai (Healthy)",  "value": f"{probs.get('healthy',  0) * 100:.1f}%"},
                            {"label": "Azhutham (Stressed)","value": f"{probs.get('stressed', 0) * 100:.1f}%"},
                            {"label": "Paachi (Pest)",     "value": f"{probs.get('pest',     0) * 100:.1f}%"},
                        ],
                        model_name="CNN · EfficientNet-B0",
                    )

                    prob_df = pd.DataFrame({
                        "Vagai (Class)":    list(probs.keys()),
                        "Sambaviyam (Prob)": list(probs.values())
                    })
                    fig = px.bar(
                        prob_df, x="Vagai (Class)", y="Sambaviyam (Prob)",
                        color="Vagai (Class)",
                        color_discrete_map={
                            "healthy": "#2d6a4f",
                            "stressed": "#f9a825",
                            "pest": "#c62828"
                        },
                        title="Vagai Sambaviyam (Class Probabilities)"
                    )
                    fig.update_yaxes(range=[0, 1])
                    st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Panir padam upload seyyungal — arogya nilai arivom. (Upload a crop image to classify health.)")
        st.markdown("**Maadiri Vagaigal (Sample Classes):**")
        c1, c2, c3 = st.columns(3)
        c1.success("🟢 Nanmai (Healthy) – Pacchai kanoppy")
        c2.warning("🟡 Azhutham (Stressed) – Manjal, DSI / nutrient shortage")
        c3.error("🔴 Paachi (Pest) – Irutu pulli, web, thinnikkai")


# ════════════════════════════════════════════════════════════
# TAB 5 – NLP AAIVU (NLP ANALYZER)
# ════════════════════════════════════════════════════════════
with tab_nlp:
    st.header("📝 NLP Tharai Arikkai Aaivu (Field Report Analyzer)")
    st.caption("DistilBERT NER · BERT Classifier · TF-IDF Aadhaara Oolai")

    sample_texts = {
        "Paachi Echarikkai (Pest Alert)":
            "Urgent pest alert: Fall Armyworm detected in block B-12. "
            "Approximately 30% of Rice crop showing damage. "
            "Immediate foliar spray of neem oil advised.",
        "Unavu Kuraipaadu (Nutrient Deficiency)":
            "Yellowing leaves observed in Wheat plots. Soil test shows "
            "low potassium (95 ppm). MOP application at 60 kg/ha recommended.",
        "Valiya Update Illai (Normal Update)":
            "Normal_Update: Maize crop in field B-7 showing healthy growth. "
            "Leaf area index 3.2. No pest or disease observed.",
    }
    preset = st.selectbox(
        "Maadiri Unavu Tharungal (Load sample text)",
        ["Sorndha Text (Custom)"] + list(sample_texts.keys())
    )
    default_text = sample_texts.get(preset, "") if preset != "Sorndha Text (Custom)" else ""
    text = st.text_area(
        "Tharai Arikkai (Field Report Text)", value=default_text, height=120
    )

    col_nlp1, col_nlp2 = st.columns(2)
    run_ner = col_nlp1.checkbox("NER Seyyungal (Run NER)", value=True)
    run_clf = col_nlp2.checkbox("Vagai Paduthu (Run Classification)", value=True)
    model_name = st.radio("Classifier Theru", ["bert", "tfidf-lr"], horizontal=True)

    if st.button("🔍 Text Aaivu Seyyungal (Analyze Text)", type="primary", key="nlp_analyze") and text:
        with st.spinner("Aaivu nadakkiradhu… (Analyzing…)"):
            result = _api_post("/api/v1/nlp/analyze", {
                "text": text, "run_ner": run_ner,
                "run_clf": run_clf, "model_name": model_name,
            })
        if result:
            clf      = result.get("classification", "")
            conf     = result.get("clf_confidence", 0)
            entities = result.get("entities", [])

            _nlp_urgency_map = {
                "Urgent_Pest":        "critical",
                "Nutrient_Deficiency": "warning",
                "Normal_Update":      "good",
            }
            _nlp_urgency = _nlp_urgency_map.get(clf, "info")

            _nlp_actions_map = {
                "Urgent_Pest": [
                    {"icon": "🚨", "title": "Paachi Echarikkai Niyamam (Pest Alert Protocol)",
                     "detail": "Tharai kurungala udanadi ariyungal. 6 manikku ullil traps potthu scout seyyungal.",
                     "style": "rec-action-urgent"},
                    {"icon": "💊", "title": "Kulippu Thaiyaarippu (Pesticide Apply)",
                     "detail": "IPM approved contact pesticide upayogiyungal. Thethi, alavu padhivu seyyungal.",
                     "style": "rec-action-urgent"},
                ],
                "Nutrient_Deficiency": [
                    {"icon": "🧪", "title": "Mann Pariksha Schedule Seyyungal",
                     "detail": "Kuravai laabu pariksha moolam uruthi paduthungal, pinpu mattrum seyyungal.",
                     "style": "rec-action-warn"},
                    {"icon": "🌿", "title": "Unavu Kodu (Apply Fertilizer)",
                     "detail": "NLP moolam kandupidikkapatta kuraikku mannukku unavu kodu.",
                     "style": "rec-action-warn"},
                ],
                "Normal_Update": [
                    {"icon": "📁", "title": "Padhivu Seyyungal (Log Record)",
                     "detail": "Nadavadigai thevai illai. Season mudivu poriyal pattri kaattugiradharkku izhaikavum.",
                     "style": ""},
                ],
            }
            _ent_stats = [
                {"label": e.get("label", "?"), "value": e.get("text", "")}
                for e in entities[:4]
            ] or [{"label": "Entities", "value": str(len(entities))}]

            render_recommendation_card(
                title=f"NLP Echarikkai — {clf}" if clf else "NLP Aaivu",
                subtitle=f"BERT classifier + DistilBERT NER · {len(entities)} entities kandupidikkapattadu",
                urgency=_nlp_urgency,
                confidence=conf,
                crop_type=crop_type,
                farm_id=int(farm_id),
                actions=_nlp_actions_map.get(clf, []),
                stats=_ent_stats,
                model_name=f"NLP · {model_name}",
            )


# ════════════════════════════════════════════════════════════
# TAB 6 – AI AALOSAR (AI ADVISOR)
# ════════════════════════════════════════════════════════════
with tab_advisor:
    st.header("🤖 AI Vivasaay Aalosar (AI Farming Advisor)")
    st.caption("Phi-3-mini QLoRA moolam serithu padippikkappattathu · Ollama · Rule-based Pinjari")

    with st.form("advisor_form"):
        c1, c2 = st.columns(2)
        temp_adv = c1.number_input("Veppanilai (°C)", -5.0, 50.0, 30.0)
        hum_adv  = c2.number_input("Orapam (%)", 0.0, 100.0, 72.0)
        rain_adv = c1.number_input("Mazhai (mm)", 0.0, 80.0, 2.0)
        n_adv    = c2.number_input("Mann N (ppm)", 30.0, 300.0, 95.0)
        p_adv    = c1.number_input("Mann P (ppm)", 5.0, 90.0, 28.0)
        k_adv    = c2.number_input("Mann K (ppm)", 50.0, 500.0, 185.0)
        ph_adv   = c1.number_input("Mann pH", 4.0, 9.0, 6.2)
        dsi_adv  = c2.slider("Vattam Alavu (DSI)", 0.0, 1.0, 0.6)
        pest_adv = c1.slider("Paachi Azhutham (Pest Pressure)", 0.0, 1.0, 0.15)
        cnn_adv  = c2.selectbox(
            "CNN Nilai (CNN Status)",
            ["healthy", "stressed", "pest"],
            format_func=lambda x: {"healthy": "Nanmai", "stressed": "Azhutham", "pest": "Paachi"}.get(x, x)
        )
        nlp_adv  = st.selectbox(
            "NLP Echarikkai (NLP Alert)",
            ["Normal_Update", "Nutrient_Deficiency", "Urgent_Pest"],
            format_func=lambda x: {
                "Normal_Update": "Valiya Update Illai",
                "Nutrient_Deficiency": "Unavu Kuraipaadu",
                "Urgent_Pest": "Paachi Aapatthu"
            }.get(x, x)
        )
        submit = st.form_submit_button("💡 Vivasaay Aalocanai Kodu (Get Farming Advice)", type="primary")

    if submit:
        ctx = {
            "farm_id": int(farm_id), "crop_type": crop_type,
            "temperature": temp_adv, "humidity": hum_adv,
            "rainfall": rain_adv, "soil_N": n_adv,
            "soil_P": p_adv, "soil_K": k_adv, "soil_pH": ph_adv,
            "drought_stress_index": dsi_adv, "pest_pressure": pest_adv,
            "cnn_status": cnn_adv, "nlp_alert": nlp_adv,
            "lstm_health_score": round(1.0 - 0.4 * dsi_adv - 0.3 * pest_adv, 2),
        }
        with st.spinner("AI Aalocanai Theyyaarippu… (Generating advice…)"):
            try:
                from src.slm.ollama_deploy import get_farming_advice
                advice = get_farming_advice(ctx)
            except Exception:
                from src.slm.ollama_deploy import _rule_based_advice
                advice = _rule_based_advice(ctx)

        _cnn_urg_map = {"pest": "critical", "stressed": "warning", "healthy": "good"}
        _nlp_urg_map = {"Urgent_Pest": "critical", "Nutrient_Deficiency": "warning", "Normal_Update": "good"}
        _scores = [
            _cnn_urg_map.get(cnn_adv, "info"),
            _nlp_urg_map.get(nlp_adv, "info"),
            "critical" if dsi_adv > 0.7 else "warning" if dsi_adv > 0.4 else "good",
            "critical" if pest_adv > 0.5 else "warning" if pest_adv > 0.25 else "good",
        ]
        _adv_urgency = (
            "critical" if "critical" in _scores else
            "warning"  if "warning"  in _scores else "good"
        )
        _health = ctx["lstm_health_score"]

        _adv_actions = []
        if dsi_adv > 0.4:
            _adv_actions.append({
                "icon": "💧", "title": "Neer Paaychchi Seri Seyyungal (Adjust Irrigation)",
                "detail": f"DSI={dsi_adv:.2f}. Neer paaychchi alavu uyarttungal — 70% field capacity tharankam.",
                "style": "rec-action-urgent" if dsi_adv > 0.65 else "rec-action-warn"
            })
        if pest_adv > 0.25:
            _adv_actions.append({
                "icon": "🐛", "title": "Paachi Karuppu Nadavadigai (Pest Management)",
                "detail": f"Paachi={pest_adv:.2f}. 24 manikku ullil bio-pesticide seyyungal. Panir varisaiygalai thadungal.",
                "style": "rec-action-urgent" if pest_adv > 0.5 else "rec-action-warn"
            })
        if n_adv < 100:
            _adv_actions.append({
                "icon": "🧪", "title": "Nadarasambu Kodu (Nitrogen Top-up)",
                "detail": f"N={n_adv:.0f} ppm (100 ppm keezhey). Urea @ 50 kg/ha pottungal.",
                "style": "rec-action-warn"
            })
        if cnn_adv == "stressed":
            _adv_actions.append({
                "icon": "☀️", "title": "Kanoppy Azhutham Paariksai (Canopy Stress Response)",
                "detail": "CNN: azhuttam kaanapadugindrana. Veppam / vattam aaraayungal. Anti-transpirant spray seyyungal.",
                "style": "rec-action-warn"
            })
        if nlp_adv == "Urgent_Pest":
            _adv_actions.append({
                "icon": "🚨", "title": "Tharai Echarikkai Uyarttungal (Field Alert Escalation)",
                "detail": "NLP: Paachi aapatthu arikkai kaanapadugindrana. Agronomist-kku sollunga, emergency spray theyyaaru seyyungal.",
                "style": "rec-action-urgent"
            })
        if not _adv_actions:
            _adv_actions.append({
                "icon": "✅", "title": "Tharai Nilai Nannaga Irukku (Field Conditions Optimal)",
                "detail": "Ellaa kanipu mathi sariyana nilai. Vaara kaatchi thodarungal.",
                "style": ""
            })

        render_recommendation_card(
            title=f"AI Vivasaay Thitta — {crop_type}",
            subtitle="Phi-3-mini SLM · Pala Modal Odukkam (ML + CNN + NLP + LSTM)",
            urgency=_adv_urgency,
            crop_type=crop_type,
            farm_id=int(farm_id),
            confidence=_health,
            actions=_adv_actions,
            stats=[
                {"label": "CNN Nilai",       "value": {"healthy": "Nanmai", "stressed": "Azhutham", "pest": "Paachi"}.get(cnn_adv, cnn_adv)},
                {"label": "NLP Echarikkai", "value": nlp_adv},
                {"label": "Udalnalampu",    "value": f"{_health:.2f}"},
                {"label": "DSI",            "value": f"{dsi_adv:.2f}"},
                {"label": "Paachi",         "value": f"{pest_adv:.2f}"},
                {"label": "Mann pH",        "value": f"{ph_adv:.1f}"},
            ],
            advice_text=advice,
            model_name="SLM · Phi-3-mini-QLoRA via Ollama",
        )
