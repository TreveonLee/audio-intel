"""
Unit tests for core.vad.VADProcessor.chunk_generator — the segment-merging
logic that groups speech into chunks no longer than chunk_duration_s.
The Silero model is not loaded; get_speech_segments is stubbed.
"""
import numpy as np

from core.vad import VADProcessor, SpeechSegment

SR = 16000


def _speech(start, end):
    n = int((end - start) * SR)
    return SpeechSegment(start_s=start, end_s=end, audio=np.zeros(n, dtype="float32"), sample_rate=SR)


def test_chunk_generator_merges_up_to_max_duration():
    v = VADProcessor()
    segs = [_speech(0.0, 2.0), _speech(2.0, 4.0), _speech(4.0, 6.0)]
    v.get_speech_segments = lambda audio, sample_rate=SR: segs

    out = list(v.chunk_generator(np.zeros(6 * SR, dtype="float32"), SR, chunk_duration_s=5.0))
    assert len(out) == 2
    assert out[0].audio.shape[0] == 4 * SR   # seg0 + seg1 merged (4s <= 5s)
    assert out[1].audio.shape[0] == 2 * SR   # seg2 flushed as remainder


def test_chunk_generator_empty_when_no_speech():
    v = VADProcessor()
    v.get_speech_segments = lambda audio, sample_rate=SR: []
    out = list(v.chunk_generator(np.zeros(SR, dtype="float32"), SR, chunk_duration_s=5.0))
    assert out == []
