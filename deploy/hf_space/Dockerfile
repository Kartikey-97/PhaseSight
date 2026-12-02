FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp \
    MPLBACKEND=Agg \
    PHASESIGHT_DB_PATH=/tmp/phasesight_demo.db \
    PHASESIGHT_STORAGE_ROOT=/tmp/phasesight_storage \
    PHASESIGHT_ALLOWED_ORIGINS=* \
    PHASESIGHT_DEMO_MODE=true

WORKDIR /app

# Install OpenCV & headless graphics system libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libxcb1 \
    libxext6 \
    libxrender1 \
    libsm6 \
    && rm -rf /var/lib/apt/lists/*

# Install PhaseSight runtime, ML ensemble (SoftVotingEnsemble + LightGBM), and FastAPI
COPY pyproject.toml README.md ./
COPY phasesight ./phasesight
COPY backend ./backend
COPY models ./models
COPY data/portable ./data/portable
COPY reports ./reports

RUN python -m pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[backend]" \
    && useradd -m -u 1000 user \
    && mkdir -p /tmp/phasesight_storage \
    && chown -R 1000:1000 /app /tmp/phasesight_storage

USER user

EXPOSE 7860

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
