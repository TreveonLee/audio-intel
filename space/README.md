---
title: Audio Intelligence API
emoji: 🎙️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
pinned: false
license: mit
---

# Audio Intelligence API — Demo Space

Self-hosted, open alternative to AssemblyAI / Deepgram. This Space is a Gradio
UI over the project's pipeline: **faster-whisper** transcription + **pyannote**
speaker diarization + structured extraction.

> **Note on `sdk_version`:** `5.9.1` is a placeholder — if HuggingFace flags it,
> bump it to a current Gradio release. (I couldn't verify the exact latest
> version offline.)

## How this Space works

The demo imports `core.pipeline.AudioIntelPipeline` from the project code, so the
Space repo must contain the full project (not just `app.py`). See deploy steps.

- **Transcription + diarization** run live on CPU. First request downloads the
  whisper + pyannote models (slow once, then cached in the Space).
- **LLM extraction** runs on a local Ollama server, which is **not available on
  Spaces**, so it degrades gracefully to a note. It works when you self-host.

## Deploy steps

From a machine logged into HuggingFace (`huggingface-cli login`):

1. **Create the Space** (Gradio SDK, CPU basic is fine to start):
   ```bash
   huggingface-cli repo create audio-intel --type space --space_sdk gradio
   ```

2. **Assemble the Space repo** — it needs the project code + this `app.py` +
   this `README.md` at the **root**, plus a `requirements.txt` that includes
   `gradio`. The simplest way:
   ```bash
   # from the project root, in a clean clone of the Space repo:
   cp -r core config.py utils api main.py <space-repo>/
   cp space/app.py space/README.md <space-repo>/
   # requirements: project deps + gradio (see below)
   cat requirements.txt space/requirements.txt > <space-repo>/requirements.txt
   ```

3. **Set the HF token secret** (required for pyannote): in the Space Settings →
   *Variables and secrets* → add `HF_TOKEN` = your read token (accept pyannote
   terms at https://hf.co/pyannote/speaker-diarization-3.1 first).

4. **Push**:
   ```bash
   cd <space-repo> && git add . && git commit -m "Audio Intelligence demo" && git push
   ```

The Space will build and start serving the Gradio UI.

## CPU / torch note

HuggingFace CPU Spaces should install **CPU-only torch**. Add this line to the
**top** of the Space's `requirements.txt` so it doesn't pull the multi-GB CUDA
build (mirrors the Docker fix):

```
--extra-index-url https://download.pytorch.org/whl/cpu
```

Use whatever `torch` / `torchaudio` / `pyannote.audio` versions the project's
`requirements.txt` settles on (the Docker build is being tuned for a working
CPU combination — reuse those exact pins here).
