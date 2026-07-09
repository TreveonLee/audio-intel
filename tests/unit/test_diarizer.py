"""
Unit tests for core.diarizer — the overlap-based speaker assignment (pure logic)
plus the graceful-degradation and availability behavior of Diarizer.
No pyannote model is loaded.
"""
from dataclasses import dataclass

import numpy as np

from config import settings
from core.diarizer import assign_speakers, DiarizedSegment, Diarizer


@dataclass
class _Seg:
    start_s: float
    end_s: float
    speaker: str = ""


def test_assign_by_max_overlap():
    transcript = [_Seg(0.0, 2.0), _Seg(2.0, 4.0)]
    diar = [DiarizedSegment("SPEAKER_00", 0.0, 2.1),
            DiarizedSegment("SPEAKER_01", 1.9, 4.0)]
    out = assign_speakers(transcript, diar)
    assert out[0].speaker == "SPEAKER_00"   # 2.0s overlap vs 0.1s
    assert out[1].speaker == "SPEAKER_01"   # 2.0s overlap vs 0.1s


def test_no_diarization_labels_unknown():
    out = assign_speakers([_Seg(0.0, 1.0)], [])
    assert out[0].speaker == "SPEAKER_UNKNOWN"


def test_no_overlap_labels_unknown():
    out = assign_speakers([_Seg(10.0, 11.0)], [DiarizedSegment("SPEAKER_00", 0.0, 1.0)])
    assert out[0].speaker == "SPEAKER_UNKNOWN"


def test_diarize_returns_empty_without_pipeline():
    dz = Diarizer()
    dz._load = lambda: None   # skip any real load
    dz._pipeline = None
    assert dz.diarize(np.zeros(16000, dtype="float32"), 16000) == []


def test_is_available_reflects_token(monkeypatch):
    monkeypatch.setattr(settings, "hf_token", "")
    assert Diarizer().is_available is False
    monkeypatch.setattr(settings, "hf_token", "hf_dummy")
    assert Diarizer().is_available is True
