"""
Speaker diarization using pyannote.audio 3.x.
Assigns speaker labels to transcript segments.

SETUP REQUIRED:
  1. Accept pyannote terms at https://hf.co/pyannote/speaker-diarization-3.1
  2. Set HF_TOKEN in your .env file
"""
import numpy as np
import torch
from dataclasses import dataclass

from config import settings
from utils.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class DiarizedSegment:
    speaker: str          # e.g. "SPEAKER_00"
    start_s: float
    end_s: float


class Diarizer:
    """
    Wraps pyannote speaker-diarization-3.1 pipeline.
    Requires a HuggingFace token (free) for model download.
    """

    def __init__(self):
        self._pipeline = None

    def _load(self):
        if self._pipeline is not None:
            return

        if not settings.hf_token:
            log.warning(
                "HF_TOKEN not set — diarization disabled. "
                "Set HF_TOKEN in .env to enable speaker labels."
            )
            return

        try:
            from pyannote.audio import Pipeline

            log.info("Loading pyannote diarization pipeline...")
            self._pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                token=settings.hf_token,
            )

            # Use GPU if available
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self._pipeline.to(device)
            log.info("pyannote pipeline loaded", device=str(device))

        except Exception as e:
            log.error("Failed to load pyannote pipeline", error=str(e))
            self._pipeline = None

    def diarize(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        num_speakers: int | None = None,
    ) -> list[DiarizedSegment]:
        """
        Run speaker diarization on audio array.
        Returns list of DiarizedSegment with speaker labels + timestamps.
        If pipeline failed to load, returns empty list (graceful degradation).
        """
        self._load()

        if self._pipeline is None:
            log.warning("Diarization skipped — pipeline not available")
            return []

        import torch

        # pyannote expects a dict with waveform tensor + sample_rate
        waveform = torch.from_numpy(audio).float().unsqueeze(0)  # (1, samples)

        kwargs = {"num_speakers": num_speakers} if num_speakers else {
            "min_speakers": settings.min_speakers,
            "max_speakers": settings.max_speakers,
        }

        result = self._pipeline(
            {"waveform": waveform, "sample_rate": sample_rate},
            **kwargs,
        )

        # pyannote 4.x returns a DiarizeOutput wrapper; 3.x returned the
        # Annotation directly. Unwrap to the speaker_diarization Annotation.
        annotation = getattr(result, "speaker_diarization", result)

        segments = []
        for turn, _, speaker in annotation.itertracks(yield_label=True):
            segments.append(
                DiarizedSegment(
                    speaker=speaker,
                    start_s=turn.start,
                    end_s=turn.end,
                )
            )

        log.info(
            "Diarization complete",
            segments=len(segments),
            speakers=len({s.speaker for s in segments}),
        )
        return segments

    @property
    def is_available(self) -> bool:
        return bool(settings.hf_token)


def assign_speakers(
    transcript_segments: list,
    diarized_segments: list[DiarizedSegment],
) -> list:
    """
    Map speaker labels onto transcript segments by overlap.
    Each transcript segment gets the speaker with the most overlap.
    Falls back to 'SPEAKER_UNKNOWN' if no diarization available.
    """
    if not diarized_segments:
        for seg in transcript_segments:
            seg.speaker = "SPEAKER_UNKNOWN"
        return transcript_segments

    for t_seg in transcript_segments:
        best_speaker = "SPEAKER_UNKNOWN"
        best_overlap = 0.0

        for d_seg in diarized_segments:
            overlap_start = max(t_seg.start_s, d_seg.start_s)
            overlap_end = min(t_seg.end_s, d_seg.end_s)
            overlap = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = d_seg.speaker

        t_seg.speaker = best_speaker

    return transcript_segments
