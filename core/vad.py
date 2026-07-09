"""
Voice Activity Detection using Silero VAD.
Segments audio into speech/non-speech regions before transcription.
This significantly improves RTF by skipping silence.
"""
import numpy as np
import torch
from typing import Generator
from dataclasses import dataclass

from config import settings
from utils.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class SpeechSegment:
    start_s: float
    end_s: float
    audio: np.ndarray
    sample_rate: int = 16000


class VADProcessor:
    """
    Wraps Silero VAD for speech/silence detection.
    Yields SpeechSegment objects from raw audio arrays.
    """

    def __init__(self):
        self._model = None
        self._utils = None

    def _load(self):
        if self._model is None:
            log.info("Loading Silero VAD model...")
            model, utils = torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                trust_repo=True,
            )
            self._model = model
            self._utils = utils
            log.info("Silero VAD loaded")

    def get_speech_segments(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
    ) -> list[SpeechSegment]:
        """
        Run VAD on a full audio array, return list of speech segments.
        Audio must be float32, mono, 16kHz.
        """
        self._load()
        get_speech_timestamps, _, _, _, _ = self._utils

        audio_tensor = torch.from_numpy(audio).float()

        timestamps = get_speech_timestamps(
            audio_tensor,
            self._model,
            threshold=settings.vad_threshold,
            min_silence_duration_ms=settings.vad_min_silence_ms,
            min_speech_duration_ms=settings.vad_min_speech_ms,
            sampling_rate=sample_rate,
            return_seconds=False,
        )

        segments = []
        for ts in timestamps:
            start_sample = ts["start"]
            end_sample = ts["end"]
            segments.append(
                SpeechSegment(
                    start_s=start_sample / sample_rate,
                    end_s=end_sample / sample_rate,
                    audio=audio[start_sample:end_sample],
                    sample_rate=sample_rate,
                )
            )

        log.debug(
            "VAD complete",
            total_segments=len(segments),
            total_speech_s=sum(s.end_s - s.start_s for s in segments),
        )
        return segments

    def chunk_generator(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        chunk_duration_s: float | None = None,
    ) -> Generator[SpeechSegment, None, None]:
        """
        Yield speech segments, merging nearby segments into chunks
        no longer than chunk_duration_s. Used for streaming simulation.
        """
        chunk_dur = chunk_duration_s or settings.chunk_duration_s
        segments = self.get_speech_segments(audio, sample_rate)

        current_audio = []
        current_start = None
        current_duration = 0.0

        for seg in segments:
            seg_dur = seg.end_s - seg.start_s

            if current_start is None:
                current_start = seg.start_s

            if current_duration + seg_dur > chunk_dur and current_audio:
                # Flush current chunk
                merged = np.concatenate(current_audio)
                yield SpeechSegment(
                    start_s=current_start,
                    end_s=current_start + current_duration,
                    audio=merged,
                    sample_rate=sample_rate,
                )
                current_audio = []
                current_start = seg.start_s
                current_duration = 0.0

            current_audio.append(seg.audio)
            current_duration += seg_dur

        # Flush remainder
        if current_audio:
            merged = np.concatenate(current_audio)
            yield SpeechSegment(
                start_s=current_start,
                end_s=current_start + current_duration,
                audio=merged,
                sample_rate=sample_rate,
            )
