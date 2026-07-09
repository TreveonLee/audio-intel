"""
Unit tests for benchmarks.run_der helpers + DER metric wiring.
No AMI download — synthetic annotations validate the reference/hypothesis
construction and that DER responds correctly to perfect vs. degraded output.
"""
from pyannote.metrics.diarization import DiarizationErrorRate

from benchmarks.run_der import _reference_annotation, _hypothesis_annotation
from core.diarizer import DiarizedSegment


def _sample():
    return {
        "timestamps_start": [0.0, 5.0],
        "timestamps_end": [4.0, 9.0],
        "speakers": ["A", "B"],
    }


def test_reference_annotation_builds_segments():
    ref = _reference_annotation(_sample(), "s0")
    assert len(ref) == 2
    assert sorted(ref.labels()) == ["A", "B"]


def test_perfect_hypothesis_scores_zero_der():
    ref = _reference_annotation(_sample(), "s0")
    hyp = _hypothesis_annotation(
        [DiarizedSegment("SPEAKER_00", 0.0, 4.0), DiarizedSegment("SPEAKER_01", 5.0, 9.0)], "s0")
    der = DiarizationErrorRate()(ref, hyp)
    assert der < 0.01   # label names differ but optimal mapping → ~0


def test_missed_speaker_inflates_der():
    ref = _reference_annotation(_sample(), "s0")
    hyp = _hypothesis_annotation([DiarizedSegment("SPEAKER_00", 0.0, 4.0)], "s0")
    comp = DiarizationErrorRate()(ref, hyp, detailed=True)
    assert comp["diarization error rate"] > 0.3
    assert comp["missed detection"] > 0.0
