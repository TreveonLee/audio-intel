FROM python:3.11-slim

# System deps: ffmpeg for audio format support, libsndfile for soundfile
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU-only torch FIRST so pyannote.audio doesn't pull the multi-GB CUDA
# build. This keeps the image small and honors CPU-only deployment (rule #9).
# BuildKit cache mount keeps downloaded wheels across build attempts (resumable
# on slow connections).
# Pin to the versions proven to work with pyannote.audio 4.0.5 (matches the
# tested native env). Unpinned installs a torchaudio that breaks pyannote.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install torch==2.12.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cpu

# Install remaining Python deps (layer caching)
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Copy source
COPY . .

# Pre-download Whisper model at build time (baked into image)
# Skips pyannote (requires HF_TOKEN at runtime)
ARG WHISPER_MODEL=base
ENV WHISPER_MODEL=${WHISPER_MODEL}
RUN python scripts/download_models.py || true

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
