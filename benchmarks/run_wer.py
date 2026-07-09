"""
WER benchmark on LibriSpeech test-clean.
Downloads ~400MB of data on first run.

Usage:
    python -m benchmarks.run_wer --samples 100 --output benchmarks/results/wer.json
"""
import argparse
import io
import json
import os
import re
import time
from pathlib import Path

import soundfile as sf
from datasets import load_dataset, Audio
from jiwer import wer, cer

from core.transcriber import Transcriber
from utils.audio import SAMPLE_RATE
from utils.logging_config import setup_logging, get_logger

log = get_logger(__name__)


def normalize_text(text: str) -> str:
    """
    Standard WER normalization: lowercase, strip punctuation (keeping
    apostrophes for contractions), collapse whitespace. Applied to BOTH
    reference and hypothesis — LibriSpeech references have no punctuation
    but Whisper emits it, so skipping this inflates WER badly.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s']", " ", text)   # drop punctuation except apostrophe
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def run_wer_benchmark(num_samples: int = 100, output_path: str = "benchmarks/results/wer.json"):
    setup_logging()
    log.info("Loading LibriSpeech test-clean dataset", samples=num_samples)

    # datasets>=4 dropped script-based loaders; the canonical data now lives
    # in the parquet repo openslr/librispeech_asr. Stream it so we only pull
    # the samples we actually consume instead of the whole multi-GB config.
    ds = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="test",
        streaming=True,
    )
    # datasets>=5 decodes audio via torchcodec, which needs system FFmpeg libs.
    # Disable decoding and read the FLAC bytes with soundfile instead.
    ds = ds.cast_column("audio", Audio(decode=False))

    transcriber = Transcriber()
    results = []
    all_references = []
    all_hypotheses = []

    for i, sample in enumerate(ds):
        if i >= num_samples:
            break
        audio = sample["audio"]
        raw = audio["bytes"] if audio.get("bytes") else open(audio["path"], "rb").read()
        audio_array, sr = sf.read(io.BytesIO(raw), dtype="float32")
        reference = normalize_text(sample["text"])

        t0 = time.perf_counter()
        result = transcriber.transcribe(audio_array, sr)
        elapsed = time.perf_counter() - t0

        hypothesis = normalize_text(" ".join(s.text for s in result.segments))

        sample_wer = wer(reference, hypothesis)
        all_references.append(reference)
        all_hypotheses.append(hypothesis)

        results.append({
            "sample_id": i,
            "reference": reference,
            "hypothesis": hypothesis,
            "wer": round(sample_wer, 4),
            "rtf": round(result.rtf, 4),
            "duration_s": round(result.duration_s, 2),
            "inference_s": round(elapsed, 3),
        })

        if (i + 1) % 10 == 0:
            log.info(f"Progress: {i+1}/{num_samples}")

    overall_wer = wer(all_references, all_hypotheses)
    overall_cer = cer(all_references, all_hypotheses)
    avg_rtf = sum(r["rtf"] for r in results) / len(results)

    summary = {
        "model": os.getenv("WHISPER_MODEL", "base"),
        "dataset": "librispeech_test_clean",
        "num_samples": num_samples,
        "overall_wer": round(overall_wer, 4),
        "overall_cer": round(overall_cer, 4),
        "avg_rtf": round(avg_rtf, 4),
        "samples": results,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    log.info(
        "WER benchmark complete",
        wer=f"{overall_wer:.1%}",
        cer=f"{overall_cer:.1%}",
        avg_rtf=round(avg_rtf, 3),
        output=output_path,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run WER benchmark on LibriSpeech")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--output", default="benchmarks/results/wer.json")
    args = parser.parse_args()
    run_wer_benchmark(args.samples, args.output)
