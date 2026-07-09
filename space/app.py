"""
Gradio demo for the Audio Intelligence API — a HuggingFace Space UI.

Wraps the existing AudioIntelPipeline: upload/record audio → speaker-labeled
transcript + structured extraction, with live RTF and speaker count.

Deploy notes:
- Set HF_TOKEN as a Space secret (required for pyannote diarization).
- LLM extraction runs on a local Ollama server, which is NOT available on
  Spaces, so extraction degrades gracefully to a note. Transcription +
  diarization are the demo's focus.
- CPU Space: first request downloads the whisper + pyannote models (slow once,
  then cached).
"""
import os
import sys

# Make the project importable whether app.py sits at the repo root (deployed
# Space) or in the space/ subfolder (in-repo scaffold).
_here = os.path.dirname(os.path.abspath(__file__))
for _cand in (_here, os.path.dirname(_here)):
    if os.path.isdir(os.path.join(_cand, "core")):
        if _cand not in sys.path:
            sys.path.insert(0, _cand)
        break

import gradio as gr

from core.pipeline import AudioIntelPipeline

pipeline = AudioIntelPipeline()


def analyze(audio_path: str, num_speakers: int):
    if not audio_path:
        return "Please upload or record some audio.", "", ""

    speakers = int(num_speakers) if num_speakers and num_speakers > 0 else None
    result = pipeline.process_file(audio_path, num_speakers=speakers)

    transcript = result.transcript_text or "_(no speech detected)_"

    metrics = (
        f"**Language:** {result.language} "
        f"({result.language_probability:.0%})  \n"
        f"**Speakers:** {result.speaker_count}  \n"
        f"**Duration:** {result.duration_s:.1f}s  \n"
        f"**RTF:** {result.rtf:.2f}  (｜ < 1.0 = faster than real-time)  \n"
        f"**Processing time:** {result.total_time_s:.1f}s"
    )

    ex = result.extraction
    if ex.extraction_enabled:
        items = "\n".join(f"- {a}" for a in ex.action_items) or "_none_"
        topics = ", ".join(ex.key_topics) or "_none_"
        extraction = (
            f"**Summary:** {ex.summary}\n\n"
            f"**Sentiment:** {ex.sentiment}\n\n"
            f"**Key topics:** {topics}\n\n"
            f"**Action items:**\n{items}"
        )
    else:
        extraction = (
            "_LLM extraction is disabled here — it runs on a local Ollama server, "
            "which isn't available on HuggingFace Spaces. Transcription and speaker "
            "diarization above are the live demo._"
        )

    return transcript, metrics, extraction


with gr.Blocks(title="Audio Intelligence API") as demo:
    gr.Markdown(
        "# 🎙️ Audio Intelligence API\n"
        "Self-hosted, open alternative to AssemblyAI / Deepgram: **faster-whisper** "
        "transcription + **pyannote** speaker diarization + structured extraction. "
        "Upload or record audio to see a speaker-labeled transcript."
    )
    with gr.Row():
        with gr.Column():
            audio_in = gr.Audio(type="filepath", label="Audio (upload or record)")
            num_speakers = gr.Slider(
                0, 10, value=0, step=1,
                label="Expected speakers (0 = auto-detect)",
            )
            run = gr.Button("Analyze", variant="primary")
        with gr.Column():
            transcript_out = gr.Markdown(label="Speaker-labeled transcript")
            metrics_out = gr.Markdown(label="Metrics")
            extraction_out = gr.Markdown(label="Structured extraction")

    run.click(
        analyze,
        inputs=[audio_in, num_speakers],
        outputs=[transcript_out, metrics_out, extraction_out],
    )

    # One-click example: a short 2-speaker mock meeting (shows off diarization).
    # Relative path (Gradio serves files from the app dir); wrapped so a bad
    # example can never take down the whole app at startup.
    try:
        if os.path.exists("examples/meeting_demo.wav"):
            gr.Examples(
                examples=[["examples/meeting_demo.wav", 2]],
                inputs=[audio_in, num_speakers],
                label="▶ Try an example — a 2-speaker meeting clip (then hit Analyze)",
                cache_examples=False,  # don't run models at build time
            )
    except Exception as _e:  # noqa: BLE001 - never let examples break startup
        print("examples disabled:", _e)

    gr.Markdown(
        "Powered by faster-whisper (CTranslate2, CPU int8) · pyannote.audio · Silero VAD. "
        "Source: self-hostable API with REST + WebSocket streaming."
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
