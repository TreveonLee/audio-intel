"""
DER (Diarization Error Rate) benchmark on the AMI Meeting Corpus.

Runs our pyannote-based Diarizer over AMI test audio and compares against the
reference speaker annotations using pyannote.metrics. Reports overall DER plus
its components (confusion, missed detection, false alarm).

Requires:
  - HF_TOKEN in .env with pyannote terms accepted (same as runtime diarization)
  - The AMI dataset (large first-time download)

Default dataset is `diarizers-community/ami`, whose samples expose:
  audio, timestamps_start (list[float]), timestamps_end (list[float]),
  speakers (list[str]).

Usage:
    python -m benchmarks.run_der --samples 20
    python -m benchmarks.run_der --dataset diarizers-community/ami --config ihm --split test
"""
import argparse
import io
import json
import time
from datetime import datetime
from pathlib import Path

import soundfile as sf
from datasets import load_dataset, Audio
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

from core.diarizer import Diarizer
from utils.logging_config import setup_logging, get_logger

log = get_logger(__name__)


def _reference_annotation(sample, uri: str) -> Annotation:
    """Build a pyannote reference Annotation from AMI sample fields."""
    starts = sample["timestamps_start"]
    ends = sample["timestamps_end"]
    speakers = sample["speakers"]
    ref = Annotation(uri=uri)
    for s, e, spk in zip(starts, ends, speakers):
        if e > s:
            ref[Segment(float(s), float(e))] = str(spk)
    return ref


def _hypothesis_annotation(segments, uri: str) -> Annotation:
    """Build a pyannote hypothesis Annotation from our DiarizedSegment list."""
    hyp = Annotation(uri=uri)
    for d in segments:
        if d.end_s > d.start_s:
            hyp[Segment(d.start_s, d.end_s)] = d.speaker
    return hyp


def _write_summary(output_path, dataset, config, split, metric, results) -> dict:
    """Write the running DER summary to disk; returns the summary dict."""
    summary = {
        "dataset": f"{dataset}:{config}:{split}",
        "num_samples": len(results),
        "overall_der": round(abs(metric), 4),
        "samples": results,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_der_benchmark(
    num_samples: int = 20,
    output_path: str | None = None,
    dataset: str = "diarizers-community/ami",
    config: str = "ihm",
    split: str = "test",
):
    setup_logging()

    if output_path is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"benchmarks/results/der_{ts}.json"

    log.info("Loading AMI dataset", dataset=dataset, config=config, split=split, samples=num_samples)
    ds = load_dataset(dataset, config, split=split, streaming=True)
    # Read raw audio bytes with soundfile instead of the torchcodec decoder.
    ds = ds.cast_column("audio", Audio(decode=False))

    diarizer = Diarizer()
    if not diarizer.is_available:
        raise RuntimeError(
            "Diarization unavailable — set HF_TOKEN in .env and accept pyannote terms."
        )

    metric = DiarizationErrorRate()
    results = []

    for i, sample in enumerate(ds):
        if i >= num_samples:
            break

        audio = sample["audio"]
        raw = audio["bytes"] if audio.get("bytes") else open(audio["path"], "rb").read()
        audio_array, sr = sf.read(io.BytesIO(raw), dtype="float32")
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)

        uri = f"sample_{i}"
        reference = _reference_annotation(sample, uri)
        if len(reference) == 0:
            log.warning("Skipping sample with empty reference", sample=i)
            continue

        t0 = time.perf_counter()
        hyp_segments = diarizer.diarize(audio_array, sr)
        elapsed = time.perf_counter() - t0
        hypothesis = _hypothesis_annotation(hyp_segments, uri)

        # detailed=True accumulates into `metric` and returns the components dict
        components = metric(reference, hypothesis, detailed=True)
        sample_der = components["diarization error rate"]

        results.append({
            "sample_id": i,
            "der": round(sample_der, 4),
            "confusion_s": round(components["confusion"], 2),
            "missed_s": round(components["missed detection"], 2),
            "false_alarm_s": round(components["false alarm"], 2),
            "ref_speakers": len(reference.labels()),
            "hyp_speakers": len(hypothesis.labels()),
            "inference_s": round(elapsed, 2),
        })

        # Write after every sample so a long/interrupted run still leaves a valid
        # partial result (AMI meetings are ~30 min each — runs are slow on CPU).
        _write_summary(output_path, dataset, config, split, metric, results)
        log.info(f"Sample {i} done", der=f"{sample_der:.1%}",
                 running_der=f"{abs(metric):.1%}", took_s=round(elapsed, 1))

    if not results:
        raise RuntimeError("No samples evaluated — check dataset schema/availability.")

    summary = _write_summary(output_path, dataset, config, split, metric, results)
    log.info("DER benchmark complete", der=f"{abs(metric):.1%}", output=output_path)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run DER benchmark on AMI")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--output", default=None)
    parser.add_argument("--dataset", default="diarizers-community/ami")
    parser.add_argument("--config", default="ihm")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()
    run_der_benchmark(args.samples, args.output, args.dataset, args.config, args.split)
