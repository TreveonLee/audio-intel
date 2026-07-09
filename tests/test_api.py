"""API endpoint tests using httpx async client."""
import io
import numpy as np
import pytest
import soundfile as sf
from httpx import AsyncClient, ASGITransport

from main import app


@pytest.fixture
def wav_bytes():
    sr = 16000
    t = np.linspace(0, 3.0, sr * 3, dtype=np.float32)
    audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    return buf.read()


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()
    # Enveloped: {success, data, error, latency_ms}
    assert body["success"] is True
    assert body["error"] is None
    assert "latency_ms" in body
    assert body["data"]["status"] == "ok"
    assert "whisper_model" in body["data"]


@pytest.mark.asyncio
async def test_transcribe_wav(wav_bytes):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
        timeout=120.0,
    ) as client:
        response = await client.post(
            "/api/v1/transcribe",
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert "latency_ms" in body
    data = body["data"]
    assert "transcript_text" in data
    assert "rtf" in data
    assert "segments" in data


@pytest.mark.asyncio
async def test_transcribe_invalid_format(wav_bytes):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/transcribe",
            files={"file": ("test.pdf", wav_bytes, "application/pdf")},
        )
    assert response.status_code == 415
    body = response.json()
    assert body["success"] is False
    assert body["data"] is None
    assert body["error"]                    # non-empty error message
    assert "latency_ms" in body
