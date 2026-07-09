"""
Central configuration. All settings read from environment variables
(or .env file). Defaults are CPU-safe for local development.
"""
from pydantic_settings import BaseSettings
from pydantic import Field
from typing import Literal


class Settings(BaseSettings):
    # ── Whisper ──────────────────────────────────────────────────────────────
    whisper_model: Literal["tiny", "base", "small", "medium", "large-v2", "large-v3"] = "base"
    whisper_device: Literal["cpu", "cuda", "auto"] = "cpu"
    whisper_compute_type: Literal["int8", "float16", "float32"] = "int8"
    whisper_language: str | None = None   # None = auto-detect

    # ── Diarization ───────────────────────────────────────────────────────────
    # Requires HuggingFace token to download pyannote models (free, one-time)
    hf_token: str = Field(default="", description="HuggingFace token for pyannote model access")
    diarization_enabled: bool = True
    min_speakers: int = 1
    max_speakers: int = 8

    # ── VAD ───────────────────────────────────────────────────────────────────
    vad_threshold: float = 0.5
    vad_min_silence_ms: int = 300
    vad_min_speech_ms: int = 250
    chunk_duration_s: float = 30.0   # seconds per chunk for file-replay streaming
    stream_chunk_s: float = 1.5      # live PCM buffered before each transcribe; smaller = lower latency, less context
    stream_beam_size: int = 1        # greedy decode in live mode for speed; batch path stays high-quality (beam 5)
    stream_whisper_model: str = "tiny"  # fast model for live partials; batch path uses whisper_model for accuracy

    # ── LLM Extraction (Ollama) ───────────────────────────────────────────────
    # Runs against a local Ollama server — no API key required.
    # Pull the model first, e.g. `ollama pull llama3.1`
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    extraction_enabled: bool = True
    extraction_model: str = "llama3.1"

    # ── API ───────────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: Literal["debug", "info", "warning", "error"] = "info"
    max_upload_mb: int = 500

    # ── Benchmark ─────────────────────────────────────────────────────────────
    benchmark_output_dir: str = "benchmarks/results"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


settings = Settings()
