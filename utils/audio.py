"""
Audio loading and normalization utilities.
All audio in the pipeline is float32, mono, 16kHz.
"""
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path

SAMPLE_RATE = 16000
SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}


def load_audio(path: str, target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Load an audio file and return (float32 mono array, sample_rate).
    Handles resampling, stereo → mono conversion, and normalization.
    Supports: wav, mp3, m4a, flac, ogg, webm, mp4.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported audio format: {ext}. Supported: {SUPPORTED_EXTENSIONS}")

    # librosa handles all formats including mp3/m4a via soundfile + ffmpeg fallback
    audio, sr = librosa.load(str(path), sr=target_sr, mono=True, dtype=np.float32)

    # Peak normalize to prevent clipping artifacts in Whisper
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.95

    return audio, target_sr


def load_audio_bytes(data: bytes, target_sr: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """
    Load audio from raw bytes (e.g. from HTTP upload or WebSocket).
    Writes to a temp buffer and delegates to load_audio.
    """
    import io
    import tempfile
    import os

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        f.write(data)
        tmp_path = f.name

    try:
        audio, sr = load_audio(tmp_path, target_sr)
    finally:
        os.unlink(tmp_path)

    return audio, sr


def resample_pcm(audio: np.ndarray, src_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """
    Normalize a raw PCM array to mono float32 at target_sr.
    Used for live streaming frames, which arrive as raw PCM (no container).
    """
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    if src_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=src_sr, target_sr=target_sr)


def audio_duration(path: str) -> float:
    """Return duration of an audio file in seconds without full decode."""
    info = sf.info(path)
    return info.duration


def validate_audio_size(file_size_bytes: int, max_mb: int) -> None:
    """Raise ValueError if file exceeds max_mb."""
    max_bytes = max_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise ValueError(
            f"File size {file_size_bytes / 1e6:.1f}MB exceeds maximum {max_mb}MB"
        )
