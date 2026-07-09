"""
ASR using faster-whisper (CTranslate2 backend).
~4-8x faster than vanilla Whisper on CPU with int8 quantization.
"""
import time
import numpy as np
from dataclasses import dataclass, field
from faster_whisper import WhisperModel

from config import settings
from utils.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class TranscriptSegment:
    text: str
    start_s: float
    end_s: float
    confidence: float            # avg log-prob mapped to [0, 1]
    words: list[dict] = field(default_factory=list)  # word-level timestamps


@dataclass
class TranscriptResult:
    segments: list[TranscriptSegment]
    language: str
    language_probability: float
    duration_s: float            # audio duration
    inference_time_s: float      # wall-clock time for this call
    rtf: float                   # real-time factor = inference_time / duration


class Transcriber:
    """
    Wraps faster-whisper. Singleton-ish — model is loaded once and reused.
    Thread-safe for concurrent requests (faster-whisper releases the GIL).
    """

    def __init__(self, model: str | None = None):
        self._model: WhisperModel | None = None
        self._model_name = model or settings.whisper_model

    def _load(self):
        if self._model is None:
            log.info(
                "Loading faster-whisper model",
                model=self._model_name,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            self._model = WhisperModel(
                model_size_or_path=self._model_name,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            log.info("faster-whisper model loaded", model=self._model_name)

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = 16000,
        initial_prompt: str | None = None,
        beam_size: int | None = None,
    ) -> TranscriptResult:
        """
        Transcribe a numpy audio array. Audio must be float32, mono.
        Returns a TranscriptResult with per-segment timing and RTF.

        beam_size: decoding beam width. Defaults to 5 (high quality, batch).
        Pass 1 for greedy decoding — ~2x faster, used by the live stream path.
        """
        self._load()

        bs = beam_size if beam_size is not None else 5
        audio_duration = len(audio) / sample_rate
        t0 = time.perf_counter()

        segments_iter, info = self._model.transcribe(
            audio,
            language=settings.whisper_language,
            word_timestamps=True,
            initial_prompt=initial_prompt,
            vad_filter=False,   # We run our own VAD upstream
            beam_size=bs,
            best_of=bs,
            temperature=0.0,
        )

        segments = []
        for seg in segments_iter:
            words = []
            if seg.words:
                words = [
                    {"word": w.word, "start": w.start, "end": w.end, "prob": w.probability}
                    for w in seg.words
                ]

            # Map avg_logprob (typically -1 to 0) to a 0-1 confidence score
            confidence = min(1.0, max(0.0, 1.0 + seg.avg_logprob))

            segments.append(
                TranscriptSegment(
                    text=seg.text.strip(),
                    start_s=seg.start,
                    end_s=seg.end,
                    confidence=confidence,
                    words=words,
                )
            )

        inference_time = time.perf_counter() - t0
        rtf = inference_time / audio_duration if audio_duration > 0 else 0.0

        log.info(
            "Transcription complete",
            model=self._model_name,
            segments=len(segments),
            language=info.language,
            input_duration_s=round(audio_duration, 2),
            inference_ms=round(inference_time * 1000),
            rtf=round(rtf, 3),
        )

        return TranscriptResult(
            segments=segments,
            language=info.language,
            language_probability=info.language_probability,
            duration_s=audio_duration,
            inference_time_s=inference_time,
            rtf=rtf,
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
