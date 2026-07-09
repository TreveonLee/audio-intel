"""Integration tests for the full pipeline (mocked diarization + extraction)."""
import numpy as np
import pytest
import soundfile as sf
import tempfile
import os

from core.pipeline import AudioIntelPipeline, PipelineResult


@pytest.fixture(scope="module")
def pipeline():
    return AudioIntelPipeline()


@pytest.fixture
def tmp_wav():
    """Create a temporary WAV file with sine audio."""
    sr = 16000
    duration = 5.0
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio, sr)
        path = f.name

    yield path
    os.unlink(path)


def test_batch_pipeline_returns_result(pipeline, tmp_wav):
    result = pipeline.process_file(tmp_wav)
    assert isinstance(result, PipelineResult)
    assert result.duration_s > 0
    assert result.rtf >= 0
    assert isinstance(result.transcript_text, str)


def test_rtf_is_finite(pipeline, tmp_wav):
    result = pipeline.process_file(tmp_wav)
    assert result.rtf >= 0.0
    assert result.rtf < 1000.0   # sanity upper bound


def test_extraction_result_present(pipeline, tmp_wav):
    result = pipeline.process_file(tmp_wav)
    assert result.extraction is not None
    assert isinstance(result.extraction.action_items, list)
