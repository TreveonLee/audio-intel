# PROJECT: Self-Hosted Streaming Audio Intelligence API

## What this project is
A self-hostable, open-source alternative to AssemblyAI and Deepgram. Combines real-time Whisper transcription, speaker diarization, and LLM-based structured extraction into a single deployable API. The differentiator is the full pipeline — streaming WebSocket endpoint + diarization + structured output + documented benchmarks — which does not exist as a clean open-source project.

## Problem statement
Meeting recordings, voice notes, and audio streams contain dense information that's expensive to extract manually. Whisper handles transcription well but most implementations stop there — no diarization, no structured output, no real-time streaming. This project ships the full pipeline as a deployable, benchmarked, self-hostable API.

## Target user
Developers building voice-first apps, meeting intelligence tools, or healthcare documentation systems who want a self-hosted alternative to AssemblyAI or Deepgram.

---

## Tech stack
- **ASR:** faster-whisper (CTranslate2 backend — 4-8x faster than vanilla Whisper)
- **VAD:** Silero VAD (voice activity detection for chunk gating)
- **Diarization:** pyannote.audio 3.x (speaker separation)
- **Structured extraction:** local Llama via Ollama (no API key required; default `llama3.1`)
- **API layer:** FastAPI + WebSockets
- **Audio ingestion:** chunked HTTP upload (batch) + WebSocket streaming
- **Serving:** Docker + NVIDIA runtime (GPU optional, CPU mode for demo)
- **Deployment target:** HuggingFace Spaces (free GPU tier) or RunPod

---

## Architecture

```
[Audio Stream / File Upload]
         ↓
[VAD: Silero VAD] → chunk detection / silence gating
         ↓
[faster-whisper] → raw transcript segments with timestamps
         ↓
[pyannote.audio] → speaker-labeled segments (SPEAKER_00, SPEAKER_01, ...)
         ↓
[LLM Extractor] → { entities, action_items, summary, sentiment }
         ↓
[WebSocket emit / REST response]
         ↓
[Benchmark Logger] → WER, RTF, latency per chunk
```

---

## Project structure to build

```
audio-intel/
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes_batch.py        # POST /transcribe, POST /diarize, POST /analyze
│   │   └── routes_stream.py       # WebSocket /ws/stream
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py              # settings, env vars, model paths
│   │   └── logging.py             # structured JSON logging
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py             # Pydantic request/response models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── transcriber.py         # faster-whisper wrapper
│   │   ├── diarizer.py            # pyannote.audio wrapper
│   │   ├── vad.py                 # Silero VAD wrapper
│   │   ├── extractor.py           # LLM structured extraction
│   │   └── pipeline.py            # orchestrates full batch pipeline
│   └── utils/
│       ├── __init__.py
│       ├── audio.py               # audio loading, resampling, chunking
│       └── benchmark.py           # WER, RTF, latency measurement
├── tests/
│   ├── unit/
│   │   ├── test_transcriber.py
│   │   ├── test_diarizer.py
│   │   ├── test_vad.py
│   │   └── test_extractor.py
│   └── integration/
│       ├── test_batch_pipeline.py
│       └── test_stream_pipeline.py
├── benchmarks/
│   ├── run_wer.py                 # WER eval on LibriSpeech
│   ├── run_rtf.py                 # real-time factor measurement
│   ├── run_der.py                 # diarization error rate on AMI
│   └── results/                   # benchmark output JSON files
├── scripts/
│   ├── download_models.py         # pre-download all model weights
│   └── test_mic.py                # quick local mic test
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md              # benchmark results table
│   └── api_reference.md
├── docker/
│   ├── Dockerfile
│   └── Dockerfile.gpu
├── .github/
│   └── workflows/
│       └── ci.yml                 # lint + unit tests on push
├── main.py                        # FastAPI app entrypoint
├── docker-compose.yml             # single-command deploy
├── docker-compose.gpu.yml         # GPU variant
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## MVP scope (build in this order)

### Milestone 1 — Batch pipeline (Week 1-2)
- File upload → VAD → faster-whisper transcription → pyannote diarization → JSON response
- Routes: `POST /transcribe`, `POST /diarize`, `POST /analyze`
- Pydantic schemas for all request/response shapes
- Audio utility: load any format via ffmpeg, resample to 16kHz mono

### Milestone 2 — Benchmarks (Week 2-3)
- WER on LibriSpeech clean-test (target: ≤ 5%)
- RTF measurement on CPU (target: < 0.8)
- Diarization DER on AMI Meeting Corpus (document result, don't need to hit a target)
- Save results to `benchmarks/results/` as JSON

### Milestone 3 — faster-whisper tuning (Week 3-4)
- Confirm RTF < 1.0 on CPU with `large-v3` or `distil-large-v3`
- Optimize: beam size, compute type (int8), VAD filter flag

### Milestone 4 — Structured extraction (Week 4-5)
- `POST /analyze` returns: `{ transcript, speakers, entities, action_items, summary }`
- LLM extractor: local Ollama (default `llama3.1`)
- Prompt templates in `services/extractor.py`

### Milestone 5 — Streaming WebSocket (Week 5-6)
- `WS /ws/stream`: client sends raw PCM chunks, server emits partial transcripts in real-time
- VAD gates chunk submission to faster-whisper
- Target: < 2s end-to-end latency (chunk received → segment emitted)

### Milestone 6 — Docker + deploy (Week 6-7)
- `docker-compose.yml` spins up API + model cache volume
- GPU variant with NVIDIA runtime
- HuggingFace Space with Gradio demo UI
- DockerHub image push via GitHub Actions

### Milestone 7 — Docs + README (Week 7)
- Benchmark table in README (WER, RTF, DER, latency)
- Comparison table: this project vs. AssemblyAI vs. Deepgram (pricing + features)
- Architecture diagram
- Quickstart: `git clone` → `docker compose up` → working API in < 5 minutes

---

## Success metrics
| Metric | Target |
|---|---|
| WER (LibriSpeech clean-test) | ≤ 5% |
| RTF on CPU | < 0.8 (faster than real-time) |
| Diarization DER (AMI) | Document result |
| Streaming latency | < 2s end-to-end |
| Deploy complexity | Single `docker compose up` |

---

## Key dependencies
```
faster-whisper>=1.0.0
pyannote.audio>=3.1.0
torch>=2.0.0
torchaudio>=2.0.0
fastapi>=0.110.0
uvicorn[standard]>=0.29.0
websockets>=12.0
python-multipart>=0.0.9
pydantic>=2.0.0
pydantic-settings>=2.0.0
ollama>=0.3.3
jiwer>=3.0.0          # WER calculation
soundfile>=0.12.1
librosa>=0.10.0
silero-vad>=4.0.0
numpy>=1.24.0
```

---

## Environment variables (.env)
```
# Model settings
WHISPER_MODEL=large-v3          # or distil-large-v3 for speed
WHISPER_COMPUTE_TYPE=int8       # int8 for CPU, float16 for GPU
WHISPER_DEVICE=cpu              # cpu or cuda
DIARIZATION_MODEL=pyannote/speaker-diarization-3.1

# LLM extraction (Ollama — local, no API key)
OLLAMA_BASE_URL=http://localhost:11434
EXTRACTION_MODEL=llama3.1

# API keys
HF_TOKEN=                       # required for pyannote model download

# Server
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=info

# Benchmark data paths
LIBRISPEECH_PATH=./data/librispeech
AMI_PATH=./data/ami
```

---

## Coding rules for this project
1. Every service class gets a corresponding unit test file
2. All audio is normalized to 16kHz mono before any model sees it
3. Pydantic schemas live only in `models/schemas.py` — never inline
4. Benchmark scripts write to `benchmarks/results/` as timestamped JSON files
5. No model weights committed to git — use `scripts/download_models.py`
6. All endpoints return consistent JSON: `{ success, data, error, latency_ms }`
7. WebSocket messages use a typed envelope: `{ type, payload, timestamp_ms }`
8. Log every inference: model, input_duration_s, inference_ms, output_tokens
9. CPU mode must work without any CUDA dependency — use `WHISPER_DEVICE=cpu`
10. README benchmark table must be updated before any deployment

---

## Resume bullets (measured numbers filled in; DER + deploy pending)
- Built self-hosted streaming audio intelligence API combining faster-whisper (CTranslate2), pyannote.audio speaker diarization, and local-LLM structured extraction (Ollama); achieved **RTF ~0.2 on CPU** (base model, int8)
- Designed a real-time WebSocket streaming pipeline with VAD-gated chunking and a separate fast (`tiny`) decode model, achieving **~0.5s chunk-to-transcript latency (<2s end-to-end)**
- Benchmarked **4.4% WER on LibriSpeech test-clean** (base model; fixed a text-normalization bug that had overstated it as 17%); DER-on-AMI harness built (`run_der.py`), full run pending the corpus download
- Packaged as a single-command Docker deployment (CPU-only image) with a Gradio HuggingFace Space demo scaffolded and ready to publish
<!-- Fill DER% once run_der.py is run on AMI; update the deploy bullet once the Space is live. -->


---

## Start here (Milestone 1 — first session tasks)
1. `pip install faster-whisper pyannote.audio fastapi uvicorn python-multipart pydantic pydantic-settings soundfile librosa numpy`
2. Set `HF_TOKEN` in `.env` (required to download pyannote model from HuggingFace)
3. Build `app/utils/audio.py` first — load audio file, resample to 16kHz mono, return numpy array
4. Build `app/services/transcriber.py` — wrap faster-whisper, return list of `{start, end, text}` segments
5. Build `app/services/diarizer.py` — wrap pyannote, return list of `{start, end, speaker}` segments
6. Build `app/services/pipeline.py` — merge transcript + diarization segments by timestamp overlap
7. Wire `POST /transcribe` and `POST /analyze` in `app/api/routes_batch.py`
8. Test with a real audio file before touching WebSockets
```
