# Audio Intelligence API

Self-hosted streaming audio transcription with speaker diarization and structured extraction.
A privacy-first, deployable alternative to AssemblyAI and Deepgram.

**[▶ Live demo](https://huggingface.co/spaces/BlackSkully/audio-intel)** — try it in your browser.

## What it does

- **Transcription** — faster-whisper (CTranslate2 int8) runs ~4-8x faster than vanilla Whisper on CPU
- **Speaker diarization** — pyannote.audio 3.1 identifies who spoke when
- **VAD** — Silero VAD filters silence before transcription, reducing RTF significantly
- **Structured extraction** — a local Ollama LLM extracts summary, action items, entities, sentiment
- **REST + WebSocket** — batch file upload and real-time streaming endpoints
- **Benchmark harness** — RTF + streaming latency measured (see below); WER/DER scripts included, full-corpus runs pending

## Benchmarks

**Measured** (CPU, int8):

| Metric | Result | Conditions |
|--------|--------|------------|
| WER, LibriSpeech test-clean | **4.4%** (CER 1.7%) | `base` model, 100 samples, normalized |
| Avg RTF, transcription | **0.23** | `base`, over the 100 WER samples |
| Streaming latency (chunk→emit) | **0.50s** mean, 0.67s max | `tiny` live model, 1.5s chunks; 15/15 under 2s |
| DER, AMI (`ihm`) | **21.3%** (raw, no collar) | pyannote 3.1, 2 meetings, CPU |

> **DER note:** small sample (2 full ~30-min meetings) and *raw* DER — no collar
> or UEM forgiveness window, so it runs higher than collar-based numbers in
> papers. Scale up with `python -m benchmarks.run_der --samples 30` (writes
> incrementally; ~20 min/meeting on CPU).

**Not yet measured** (harness present; numbers pending a proper run):

| Metric | Status |
|--------|--------|
| WER at larger models (`small`/`medium`) | Pending — `run_wer.py --samples N` with `WHISPER_MODEL` set |
| RTF sweep across durations | Pending — `python -m benchmarks.run_rtf` |

*RTF < 1.0 means faster than real-time. Streaming uses a smaller model (`tiny`)
for low latency; the batch path uses `base`/larger for accuracy.*

## Quick start

### 1. Clone and install

```bash
git clone https://github.com/TreveonLee/audio-intel
cd audio-intel
python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env:
# - Set HF_TOKEN for speaker diarization (free at huggingface.co)
# - For structured extraction: install Ollama and run `ollama pull llama3.1`
#   (set OLLAMA_BASE_URL / EXTRACTION_MODEL to override defaults)
```

### 3. Download models

```bash
python scripts/download_models.py
```

### 4. Run

```bash
uvicorn main:app --reload
# → http://localhost:8000/docs
```

### 5. Test with your microphone

```bash
# Install sounddevice for mic input
pip install sounddevice
python scripts/test_mic.py
```

## API

### POST /api/v1/transcribe

Upload an audio file (wav, mp3, m4a, flac, ogg).

```bash
curl -X POST http://localhost:8000/api/v1/transcribe \
  -F "file=@recording.wav" \
  -F "num_speakers=2"
```

All REST responses use a consistent envelope:
`{"success": bool, "data": {...}|null, "error": string|null, "latency_ms": int}`.

Response:
```json
{
  "success": true,
  "error": null,
  "latency_ms": 4210,
  "data": {
    "transcript_text": "[SPEAKER_00] Hello, welcome to the meeting.\n[SPEAKER_01] Thanks for having me.",
    "segments": [],
    "language": "en",
    "rtf": 0.34,
    "duration_s": 45.2,
    "speaker_count": 2,
    "extraction": {
      "summary": "A meeting introduction between two speakers.",
      "action_items": ["Follow up on the proposal by Friday"],
      "entities": [{"name": "Friday", "type": "OTHER"}],
      "key_topics": ["meeting", "introduction", "proposal"],
      "sentiment": "positive",
      "extraction_enabled": true
    }
  }
}
```

### WS /ws/stream

Every server→client message is a typed envelope:
`{"type": "chunk"|"done"|"error", "payload": {...}, "timestamp_ms": int}`.
For `chunk`, `payload` is a streaming segment.

```python
import asyncio, json, websockets

async def stream():
    async with websockets.connect("ws://localhost:8000/ws/stream") as ws:
        # File replay (includes diarization):
        await ws.send(json.dumps({"type": "file", "path": "recording.wav"}))
        async for msg in ws:
            env = json.loads(msg)
            if env["type"] == "done":
                break
            if env["type"] == "chunk":
                print(env["payload"]["partial_transcript"])

asyncio.run(stream())
```

For **live** transcription, send `{"type":"start","sample_rate":16000}`, then raw
float32 PCM frames as `bytes`, then `{"type":"stop"}`. Incoming audio is
normalized to 16kHz mono automatically. Live mode skips diarization for speed
(segments are labeled `SPEAKER_UNKNOWN`).

### GET /api/v1/health

```json
{
  "success": true,
  "error": null,
  "latency_ms": 2,
  "data": {
    "status": "ok",
    "whisper_model": "base",
    "diarization_available": true,
    "extraction_available": true,
    "device": "cpu"
  }
}
```

## Docker

```bash
# Copy and edit .env first
cp .env.example .env

docker compose -f docker/docker-compose.yml up
```

## Run benchmarks

```bash
# WER on LibriSpeech test-clean (downloads ~400MB)
python -m benchmarks.run_wer --samples 100

# RTF across audio durations
python -m benchmarks.run_rtf
```

## Run tests

```bash
pytest tests/ -v
```

## vs. AssemblyAI / Deepgram

| Feature | This project | AssemblyAI | Deepgram |
|---|---|---|---|
| Self-hostable | ✅ | ❌ | ❌ |
| Data leaves your infra | ❌ Never | ✅ Always | ✅ Always |
| Cost at scale | ~$0 (compute only) | ~$0.65/hr audio | ~$0.59/hr audio |
| Speaker diarization | ✅ pyannote 3.1 | ✅ | ✅ |
| Streaming | ✅ WebSocket | ✅ | ✅ |
| Structured extraction | ✅ LLM-powered | ✅ (LeMUR) | ❌ |

## Architecture

```
[Audio File / WebSocket]
         │
    [Silero VAD]          ← strips silence, reduces compute
         │
  [faster-whisper]        ← CTranslate2 int8, ~4-8x faster than vanilla
         │
  [pyannote 3.1]          ← speaker diarization on full audio
         │
  [Speaker assignment]    ← overlap-based label assignment
         │
  [Ollama extraction]     ← summary, action items, entities (optional)
         │
  [FastAPI response]      ← REST or WebSocket stream
```

## Stack

- **ASR**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — CTranslate2 backend
- **Diarization**: [pyannote.audio](https://github.com/pyannote/pyannote-audio) 3.1
- **VAD**: [Silero VAD](https://github.com/snakers4/silero-vad)
- **Extraction**: [Ollama](https://ollama.com) — local LLM (default `llama3.1`)
- **API**: [FastAPI](https://fastapi.tiangolo.com) + uvicorn
- **Audio**: librosa + soundfile + pydub

## License

MIT
