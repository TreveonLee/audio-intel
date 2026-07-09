"""
RTF (Real-Time Factor) benchmark.
Tests transcription speed on audio of varying lengths.
RTF < 1.0 = faster than real-time.

Usage:
    python -m benchmarks.run_rtf --output benchmarks/results/rtf.json
"""
import json
import time
import numpy as np
from pathlib import Path

from core.transcriber import Transcriber
from utils.logging_config import setup_logging, get_logger

log = get_logger(__name__)

DURATIONS = [5, 10, 30, 60, 120]   # seconds of synthetic audio to test


def run_rtf_benchmark(output_path: str = "benchmarks/results/rtf.json"):
    setup_logging()
    transcriber = Transcriber()
    results = []

    for duration in DURATIONS:
        # Generate synthetic speech-like noise (sine wave + noise)
        sr = 16000
        t = np.linspace(0, duration, sr * duration, dtype=np.float32)
        audio = (0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t))).astype(np.float32)

        t0 = time.perf_counter()
        result = transcriber.transcribe(audio, sr)
        elapsed = time.perf_counter() - t0

        rtf = elapsed / duration
        results.append({
            "audio_duration_s": duration,
            "inference_time_s": round(elapsed, 3),
            "rtf": round(rtf, 4),
            "faster_than_realtime": rtf < 1.0,
        })
        log.info(f"Duration {duration}s → RTF {rtf:.3f} ({'✓' if rtf < 1.0 else '✗'} realtime)")

    summary = {
        "model": "base",
        "device": "cpu",
        "compute_type": "int8",
        "results": results,
        "avg_rtf": round(sum(r["rtf"] for r in results) / len(results), 4),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info("RTF benchmark complete", output=output_path)
    return summary


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="benchmarks/results/rtf.json")
    args = parser.parse_args()
    run_rtf_benchmark(args.output)
