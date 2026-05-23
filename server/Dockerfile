FROM python:3.11-slim AS base

# System deps for librosa/soundfile/ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
        libsndfile1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for security
RUN useradd -m -u 1000 birdid

WORKDIR /app

# Install Python deps first (layer cached until requirements change)
COPY server/requirements.txt /tmp/server-requirements.txt
RUN pip install --no-cache-dir -r /tmp/server-requirements.txt

# Copy runtime-only files
COPY --chown=birdid:birdid ml/configs          /app/ml/configs
COPY --chown=birdid:birdid server              /app/server
COPY --chown=birdid:birdid models/exported     /app/models/exported

# Data dir for SQLite persistence (overridden by volume mount in production)
RUN mkdir -p /data && chown birdid:birdid /data

USER birdid

ENV PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    BIRDID_ONNX_MODEL_PATH=models/exported/birdid.onnx \
    BIRDID_SPECIES_LIST_PATH=ml/configs/target_species.txt \
    BIRDID_AUDIO_CONFIG_PATH=ml/configs/audio.yaml

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "server.app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", \
     "--workers", "1", "--loop", "uvloop"]
