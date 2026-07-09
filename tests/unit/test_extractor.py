"""
Unit tests for core.extractor.Extractor.

The Ollama client is injected as a fake so these run with no server/model.
Covers JSON parsing, markdown-fence stripping, graceful error handling, and a
regression guard for the prompt-building bug (literal JSON braces vs .format()).
"""
import json

import httpx
import ollama

from config import settings
from core.extractor import Extractor


class _FakeClient:
    def __init__(self, content=None, exc=None):
        self._content = content
        self._exc = exc

    def chat(self, **kwargs):
        if self._exc:
            raise self._exc
        return {"message": {"content": self._content}}


def _extractor(content=None, exc=None):
    e = Extractor()
    e._client = _FakeClient(content=content, exc=exc)  # _load() won't overwrite a set client
    return e


def test_disabled_returns_disabled(monkeypatch):
    monkeypatch.setattr(settings, "extraction_enabled", False)
    r = Extractor().extract("hello world")
    assert r.extraction_enabled is False


def test_empty_transcript():
    r = _extractor(content="{}").extract("   ")
    assert r.summary == "[Empty transcript]"


def test_valid_json_parsed():
    payload = json.dumps({
        "summary": "S",
        "action_items": ["a"],
        "entities": [{"name": "X", "type": "ORG"}],
        "key_topics": ["t"],
        "sentiment": "positive",
    })
    r = _extractor(content=payload).extract("some transcript")
    assert r.extraction_enabled is True
    assert r.summary == "S"
    assert r.action_items == ["a"]
    assert r.entities == [{"name": "X", "type": "ORG"}]
    assert r.sentiment == "positive"


def test_markdown_fenced_json_is_stripped():
    inner = json.dumps({"summary": "fenced"})
    r = _extractor(content=f"```json\n{inner}\n```").extract("t")
    assert r.summary == "fenced"


def test_invalid_json_returns_parse_error():
    r = _extractor(content="not json at all").extract("t")
    assert r.extraction_enabled is True
    assert r.summary == "[Extraction parse error]"


def test_model_error_degrades():
    r = _extractor(exc=ollama.ResponseError("model not found")).extract("t")
    assert r.summary == "[Extraction model error]"
    assert r.extraction_enabled is True


def test_server_unreachable_disables():
    r = _extractor(exc=httpx.ConnectError("connection refused")).extract("t")
    assert r.extraction_enabled is False


def test_prompt_builds_with_literal_braces():
    # Regression: EXTRACTION_PROMPT contains literal JSON braces; str.format() would
    # raise KeyError. A clean parse proves prompt building didn't blow up.
    r = _extractor(content='{"summary":"ok"}').extract("transcript with {braces} inside")
    assert r.summary == "ok"
