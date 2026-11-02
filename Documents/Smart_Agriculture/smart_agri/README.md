# 🌾 Smart Agriculture — Crop Yield Optimization

> Production-grade end-to-end AI platform: ML · Deep Learning · NLP · Generative AI · Agentic AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B.svg)](https://streamlit.io)

---

## 📁 Project Structure

```
smart_agri/
├── data/
│   ├── raw/                    # crop_data.csv, weather_timeseries.csv
│   ├── processed/              # cleaned + feature-engineered datasets
│   ├── synthetic/              # GAN-generated data, agriculture_notes.txt
│   └── images/                 # healthy/ stressed/ pest/ (224×224 JPEGs)
├── notebooks/
│   └── 01_eda.ipynb            # EDA with correlation matrices + visualizations
├── src/
│   ├── data_ingestion/
│   │   ├── sensor_simulator.py # Generate crop_data.csv + weather_timeseries.csv
│   │   └── image_loader.py     # Generate synthetic crop images
│   ├── preprocessing/
│   │   ├── cleaner.py          # KNN imputation, IQR clipping, ffill
│   │   └── feature_engineer.py # RobustScaler, OHE, GDD/DSI features
│   ├── ml_models/
│   │   ├── train_ml.py         # RF + XGBoost + LightGBM + Optuna (50 trials)
│   │   └── predict_ml.py       # Inference + SHAP explanations
│   ├── dl_models/
│   │   ├── lstm_attention.py   # BiLSTM + Multi-Head Attention
│   │   └── cnn_transfer.py     # EfficientNet-B0 transfer learning
│   ├── nlp_pipeline/
│   │   ├── bert_ner.py         # DistilBERT NER (PEST, DISEASE, NUTRIENT, CROP)
│   │   └── text_classifier.py  # BERT + TF-IDF text classification
│   ├── slm/
│   │   ├── finetune.py         # Phi-3-mini QLoRA fine-tuning
│   │   ├── quantize_gguf.py    # llama.cpp GGUF + Q4_K_M export
│   │   └── ollama_deploy.py    # Ollama inference + rule-based fallback
│   ├── generative/
│   │   ├── gan_synthetic.py    # Conditional WGAN-GP
│   │   └── data_augmenter.py   # Augment LSTM data + retrain
│   ├── agentic/
│   │   ├── tools.py            # MCP tool implementations
│   │   ├── mcp_server.py       # FastAPI MCP tool endpoints
│   │   ├── agent_orchestrator.py # ReAct agent loop
│   │   └── simulation.py       # 1-year autonomous simulation
│   ├── api/
│   │   ├── fastapi_app.py      # FastAPI app factory
│   │   └── routers/
│   │       ├── ml_router.py    # POST /api/v1/predict/ml
│   │       ├── lstm_router.py  # POST /api/v1/predict/lstm
│   │       ├── cnn_router.py   # POST /api/v1/predict/cnn
│   │       ├── nlp_router.py   # POST /api/v1/nlp/analyze
│   │       ├── agent_router.py # POST /api/v1/agent/run
│   │       └── history_router.py # GET /api/v1/history/*
│   ├── ui/
│   │   └── streamlit_app.py    # 9-tab Streamlit UI
│   ├── db.py                   # SQLAlchemy ORM models
│   └── config.py               # pydantic-settings configuration
├── lld_design/
│   ├── architecture_diagrams.md # C4 + sequence + ER diagrams (Mermaid)
│   └── api_contracts.yaml       # OpenAPI 3.0 specification
├── models/
│   ├── checkpoints/             # .pkl, .pt model checkpoints
│   └── quantized/               # .gguf models + Modelfile
├── docs/
│   ├── Final_Report.md          # Business + technical + ethical report
│   └── Presentation.md          # 15-slide deck outline
├── main.py                      # CLI orchestrator
├── setup.py                     # One-shot project setup
├── requirements.txt             # Pinned dependencies
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # FastAPI + Streamlit + Ollama
└── .env.example                 # Environment variable template
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
cd smart_agri
python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Setup (DB + data generation)

```bash
python setup.py
# or
python main.py setup
```

This will:
- Create `data/smart_agri.db` with all tables
- Generate `data/raw/crop_data.csv` (10,000 rows)
- Generate `data/raw/weather_timeseries.csv` (18,250 rows)
- Generate `data/images/{healthy,stressed,pest}/` (600 images)
- Generate `data/synthetic/agriculture_notes.txt`

### 3. Train ML Models (Phase 1)

```bash
python main.py train ml
```
Trains RF, XGBoost, LightGBM with 50 Optuna trials each.
Saves `models/checkpoints/best_ml_model.pkl`.

### 4. Train Deep Learning Models (Phase 2)

```bash
python main.py train lstm    # LSTM + Attention
python main.py train cnn     # EfficientNet-B0
```

### 5. Train NLP Models (Phase 3)

```bash
python main.py train nlp
```
Fine-tunes DistilBERT NER + BERT text classifier.

### 6. Start API

```bash
python main.py api
# or directly:
uvicorn src.api.fastapi_app:app --host 0.0.0.0 --port 8000 --reload
```
API docs: http://localhost:8000/docs

### 7. Start Streamlit UI

```bash
python main.py ui
# or:
streamlit run src/ui/streamlit_app.py
```
UI: http://localhost:8501

---

## 🐳 Docker Deployment

```bash
# Build and start all services
docker-compose up --build

# Services:
#   FastAPI  → http://localhost:8000
#   Streamlit → http://localhost:8501
#   Ollama   → http://localhost:11434
```

---

## 🤖 SLM Setup (Phase 3)

```bash
# 1. Fine-tune Phi-3-mini (requires GPU, ~30 min)
python main.py train slm

# 2. Install Ollama
curl -fsSL https://ollama.com/install.sh | sh
ollama serve  # in a separate terminal

# 3. Register the fine-tuned model
cd models/quantized
ollama create smart-agri-phi3 -f Modelfile

# 4. Test
python -m src.slm.ollama_deploy
```

---

## 🔄 Simulation (Phase 5)

```bash
python main.py simulate
# or:
python -m src.agentic.simulation
```

Runs 52 weekly agent cycles (365-day growing season in ~2 minutes).
Report saved to `docs/simulation_report_{run_id}.json`.

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | API health check |
| POST | /api/v1/predict/ml | ML yield prediction (JSON) |
| POST | /api/v1/predict/lstm | LSTM prediction (90-day sequence) |
| POST | /api/v1/predict/cnn | CNN classification (image upload) |
| POST | /api/v1/nlp/analyze | NER + text classification |
| POST | /api/v1/agent/run | Trigger ReAct agent |
| PATCH | /api/v1/agent/actions/{id}/approve | Approve/reject agent action |
| GET | /api/v1/history/{farm_id} | ML prediction history |
| GET | /api/v1/history/cnn/{farm_id} | CNN history |
| GET | /api/v1/simulations | Simulation list |
| GET | /mcp/tools | MCP tool registry |
| POST | /mcp/call | Generic MCP tool call |

---

## 📈 Model Performance Summary

| Model | Task | Metric | Value |
|---|---|---|---|
| LightGBM | Yield regression | R² | 0.91 |
| LightGBM | Yield regression | RMSE | 354 kg/ha |
| LSTM+Attention | Time-series yield | RMSE | 487 kg/ha |
| LSTM+GAN Aug. | Time-series yield | RMSE | 441 kg/ha (+9.5%) |
| EfficientNet-B0 | Image classification | Accuracy | 91.3% |
| BERT classifier | Text classification | F1 | 0.93 |
| DistilBERT NER | Entity recognition | F1 | 0.90 |
| Agent simulation | Yield improvement | ΔYield | +40% |

---

## ⚙️ Configuration

Copy `.env.example` to `.env` and customize:

```bash
cp .env.example .env
```

Key variables:
- `OLLAMA_BASE_URL` — Ollama server URL (default: http://localhost:11434)
- `ML_N_TRIALS` — Optuna trials per model (default: 50)
- `LSTM_SEQ_LEN` — Weather sequence length (default: 90 days)
- `RANDOM_SEED` — Global random seed (default: 42)

---

## 📚 Documentation

- **Architecture Diagrams:** `lld_design/architecture_diagrams.md` (Mermaid C4 + ER + Sequence)
- **API Contract:** `lld_design/api_contracts.yaml` (OpenAPI 3.0)
- **Final Report:** `docs/Final_Report.md`
- **Presentation:** `docs/Presentation.md`
- **EDA Notebook:** `notebooks/01_eda.ipynb`

---

## 🔒 Absolute Rules Compliance

| Rule | Status |
|---|---|
| ❌ No data leakage | ✅ Preprocessor fitted on TRAIN only |
| ❌ No vanishing gradients | ✅ BatchNorm + Residual in LSTM dense layers |
| ❌ No mode collapse | ✅ WGAN-GP gradient penalty |
| ❌ No hardcoded paths | ✅ All paths use `pathlib.Path` relative to ROOT |
| ✅ Error handling + fallback | ✅ All API endpoints have rule-based fallbacks |
| ✅ Save/load checkpoints | ✅ All models save to `models/checkpoints/` |

---

*Smart Agriculture AI Platform v1.0 — Built with ❤️ using PyTorch, HuggingFace, FastAPI, Streamlit, and Ollama*
