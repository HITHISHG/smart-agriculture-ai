## ─────────────────────────────────────────────────────────────
## Smart Agriculture – Multi-stage Dockerfile
## Stage 1: Builder (installs deps)
## Stage 2: Runtime (lean image)
## ─────────────────────────────────────────────────────────────

FROM python:3.10-slim AS builder

WORKDIR /app

# System packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Copy only requirements first for layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# ─────────────────────────────────────────────────────────────
FROM python:3.10-slim AS runtime

WORKDIR /app

# System runtime libs
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project
COPY . .

# Create data directories
RUN mkdir -p data/raw data/processed data/synthetic data/images \
             models/checkpoints models/quantized docs

# Environment defaults
ENV API_HOST=0.0.0.0 \
    API_PORT=8000 \
    STREAMLIT_PORT=8501 \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1

EXPOSE 8000 8501

# Default: FastAPI
CMD ["uvicorn", "src.api.fastapi_app:app", "--host", "0.0.0.0", "--port", "8000"]
