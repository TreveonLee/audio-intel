"""
Unit tests for core.transcriber.Transcriber.

The faster-whisper model is replaced with a fake so we test the wrapper's
segment mapping, confidence clamping, word extraction, and RTF math — no model
download or inference.
"""
from types import SimpleNamespace

import numpy as np

from core.transcriber import Transcriber


class _FakeWord:
    def __init__(self, word, start, end, prob):
        self.word, self.start, self.end, self.probability = word, start, end, prob


class _FakeSeg:
    def __init__(self, text, start, end, avg_logprob, words):
        self.text, self.start, self.end = text, start, end
        self.avg_logprob, self.words = avg_logprob, words


def _fake_model(segments, lang="en", lang_prob=0.99):
    class _M:
        def transcribe(self, audio, **kwargs):
            info = SimpleNamespace(language=lang, language_probability=lang_prob)
            return iter(segments), info
    return _M()


def test_maps_segments_and_confidence():
    t = Transcriber()
    t._model = _fake_model([_FakeSeg(" hello ", 0.0, 1.0, -0.2,
                                     [_FakeWord("hello", 0.0, 1.0, 0.9)])])
    r = t.transcribe(np.zeros(16000, dtype="float32"), 16000)
    assert len(r.segments) == 1
    s = r.segments[0]
    assert s.text == "hello"                       # stripped
    assert abs(s.confidence - 0.8) < 1e-6          # 1.0 + (-0.2)
    assert s.words[0]["word"] == "hello"
    assert r.language == "en"
    assert r.rtf >= 0.0


def test_confidence_is_clamped():
    t = Transcriber()
    t._model = _fake_model([_FakeSeg("x", 0.0, 1.0, -5.0, None)])
    r = t.transcribe(np.zeros(16000, dtype="float32"), 16000)
    assert r.segments[0].confidence == 0.0         # 1.0 + (-5.0) clamped to 0


def test_uses_configured_model_name():
    t = Transcriber(model="tiny")
    assert t._model_name == "tiny"
