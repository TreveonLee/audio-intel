"""
Unit tests for the live streaming path of AudioIntelPipeline.stream_pcm.

VAD and the streaming transcriber are stubbed so these run fast with no model
downloads — they exercise buffering, chunk boundaries, flush, the
diarization-deferred contract, and 16kHz-mono normalization.
"""
import asyncio
import numpy as np

from core.pipeline import AudioIntelPipeline
from core.transcriber import TranscriptResult, TranscriptSegment
from core.vad import SpeechSegment

SR = 16000


def _stub_pipeline(record_sr=None):
    """Pipeline with VAD + streaming transcriber stubbed (no models)."""
    p = AudioIntelPipeline()

    def fake_vad(audio, sample_rate=SR):
        if record_sr is not None:
            record_sr.append((sample_rate, len(audio)))
        # Whole chunk counts as speech
        return [SpeechSegment(start_s=0.0, end_s=len(audio) / sample_rate,
                              audio=audio, sample_rate=sample_rate)]

    def fake_transcribe(audio, sample_rate=SR, initial_prompt=None, beam_size=None):
        dur = len(audio) / sample_rate
        return TranscriptResult(
            segments=[TranscriptSegment(text=f"seg{dur:.1f}", start_s=0.0, end_s=dur,
                                        confidence=0.9, words=[])],
            language="en", language_probability=1.0,
            duration_s=dur, inference_time_s=0.01, rtf=0.01,
        )

    p.vad.get_speech_segments = fake_vad
    p.stream_transcriber.transcribe = fake_transcribe
    return p


async def _collect(pipeline, frames, **kw):
    return [c async for c in pipeline.stream_pcm(frames, **kw)]


def _frames_of(total_s, frame_s=0.4, sr=SR):
    async def gen():
        total, step, sent = int(total_s * sr), int(frame_s * sr), 0
        while sent < total:
            n = min(step, total - sent)
            yield np.zeros(n, dtype=np.float32)
            sent += n
    return gen()


def test_chunking_and_flush():
    """12.5s at 5s chunks → two full chunks + a 2.5s flush tail = 3."""
    p = _stub_pipeline()
    out = asyncio.run(_collect(p, _frames_of(12.5), sample_rate=SR, chunk_duration_s=5.0))
    assert len(out) == 3
    assert out[0].start_s == 0.0
    assert abs(out[1].start_s - 5.0) < 1e-6
    assert out[2].end_s > 12.0          # flush tail present
    assert out[2].chunk_index == 2


def test_diarization_deferred_in_live_mode():
    """Live segments must carry the deferred speaker label, not real diarization."""
    p = _stub_pipeline()
    out = asyncio.run(_collect(p, _frames_of(5.0), sample_rate=SR, chunk_duration_s=2.0))
    assert out, "expected at least one chunk"
    assert all(s.speaker == "SPEAKER_UNKNOWN" for c in out for s in c.segments)


def test_silence_emits_nothing():
    """When VAD finds no speech, no chunk is emitted."""
    p = _stub_pipeline()
    p.vad.get_speech_segments = lambda audio, sample_rate=SR: []
    out = asyncio.run(_collect(p, _frames_of(6.0), sample_rate=SR, chunk_duration_s=2.0))
    assert out == []


def test_input_normalized_to_16k_mono():
    """Non-16k input must be resampled to 16kHz before the models see it."""
    seen = []
    p = _stub_pipeline(record_sr=seen)
    # Feed 4s of 32kHz audio; one 2s chunk should reach the model at 16kHz
    out = asyncio.run(_collect(p, _frames_of(4.0, sr=32000),
                               sample_rate=32000, chunk_duration_s=2.0))
    assert out, "expected chunks"
    assert seen, "VAD was never called"
    sr_seen, n_seen = seen[0]
    assert sr_seen == SR                      # model sees 16kHz
    assert abs(n_seen - 2.0 * SR) < 0.05 * SR  # ~2s worth of 16k samples
