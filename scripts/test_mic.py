"""
Quick test: record 5 seconds from your microphone and transcribe it.
Confirms the full pipeline works locally.

Usage:
    python scripts/test_mic.py
"""
import numpy as np
import sounddevice as sd
from utils.logging_config import setup_logging, get_logger
from core.pipeline import AudioIntelPipeline

log = get_logger(__name__)
DURATION = 5
SR = 16000


def main():
    setup_logging()
    log.info(f"Recording {DURATION} seconds... speak now!")
    audio = sd.rec(int(DURATION * SR), samplerate=SR, channels=1, dtype="float32")
    sd.wait()
    audio = audio.squeeze()

    log.info("Processing...")
    pipeline = AudioIntelPipeline()

    import tempfile, os, soundfile as sf
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio, SR)
        result = pipeline.process_file(f.name)
        os.unlink(f.name)

    print("\n" + "="*60)
    print("TRANSCRIPT:")
    print(result.transcript_text or "[No speech detected]")
    print(f"\nRTF: {result.rtf:.3f} ({'faster than realtime ✓' if result.rtf < 1 else 'slower than realtime'})")
    if result.extraction.extraction_enabled:
        print(f"\nSUMMARY: {result.extraction.summary}")
    print("="*60)


if __name__ == "__main__":
    main()
