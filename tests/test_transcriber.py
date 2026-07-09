"""Unit tests for the Transcriber module."""
import numpy as np
import pytest
from core.transcriber import Transcriber, TranscriptResult


@pytest.fixture(scope="module")
def transcriber():
    return Transcriber()


def make_sine_audio(duration_s: float = 3.0, sr: int = 16000) -> np.ndarray:
    """Generate a simple sine wave as a stand-in for speech."""
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    return (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_transcriber_loads(transcriber):
    """Model should load without error."""
    audio = make_sine_audio(1.0)
    result = transcriber.transcribe(audio)
    assert isinstance(result, TranscriptResult)


def test_rtf_returned(transcriber):
    """RTF should be a positive float."""
    audio = make_sine_audio(5.0)
    result = transcriber.transcribe(audio)
    assert result.rtf >= 0.0
    assert result.duration_s > 0.0


def test_empty_audio_does_not_crash(transcriber):
    """Very short audio should return without crashing."""
    audio = np.zeros(1600, dtype=np.float32)   # 0.1s of silence
    result = transcriber.transcribe(audio)
    assert isinstance(result, TranscriptResult)


def test_language_detected(transcriber):
    """Language field should be a non-empty string."""
    audio = make_sine_audio(3.0)
    result = transcriber.transcribe(audio)
    assert isinstance(result.language, str)
    assert len(result.language) > 0
