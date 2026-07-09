"""
Pre-download all required models before first request.
Run this once after install to avoid cold-start delays.

Usage:
    python scripts/download_models.py
"""
import sys
from utils.logging_config import setup_logging, get_logger
from config import settings

log = get_logger(__name__)


def download_whisper():
    log.info("Downloading faster-whisper model", model=settings.whisper_model)
    from faster_whisper import WhisperModel
    model = WhisperModel(
        settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    log.info("Whisper model ready")
    return model


def download_silero():
    log.info("Downloading Silero VAD model...")
    import torch
    torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        trust_repo=True,
    )
    log.info("Silero VAD ready")


def download_pyannote():
    if not settings.hf_token:
        log.warning("HF_TOKEN not set — skipping pyannote download")
        log.warning("Set HF_TOKEN in .env to enable speaker diarization")
        return

    log.info("Downloading pyannote diarization model...")
    from pyannote.audio import Pipeline
    Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        token=settings.hf_token,
    )
    log.info("pyannote model ready")


if __name__ == "__main__":
    setup_logging()
    log.info("Pre-downloading all models...")
    download_whisper()
    download_silero()
    download_pyannote()
    log.info("All models downloaded. Run: uvicorn main:app --reload")
