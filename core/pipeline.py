"""
Main pipeline orchestrator.
Coordinates: VAD → Transcription → Diarization → Extraction
Exposes both batch (full file) and streaming (chunk-by-chunk) interfaces.
"""
import time
import asyncio
import numpy as np
from dataclasses import dataclass, field
from typing import AsyncGenerator, AsyncIterator

from core.vad import VADProcessor, SpeechSegment
from core.transcriber import Transcriber, TranscriptResult, TranscriptSegment
from core.diarizer import Diarizer, assign_speakers
from core.extractor import Extractor, ExtractionResult
from config import settings
from utils.audio import load_audio, resample_pcm, SAMPLE_RATE
from utils.logging_config import get_logger

log = get_logger(__name__)


@dataclass
class SpeakerSegment:
    """A transcript segment with speaker label attached."""
    text: str
    start_s: float
    end_s: float
    speaker: str
    confidence: float
    words: list[dict] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Full output from a batch pipeline run."""
    segments: list[SpeakerSegment]
    transcript_text: str           # Full concatenated transcript
    language: str
    language_probability: float
    duration_s: float
    total_time_s: float
    rtf: float                     # Real-time factor for the full file
    extraction: ExtractionResult
    speaker_count: int


@dataclass
class StreamingChunk:
    """Output from a single streaming chunk."""
    chunk_index: int
    segments: list[SpeakerSegment]
    partial_transcript: str
    start_s: float
    end_s: float
    rtf: float


class AudioIntelPipeline:
    """
    End-to-end pipeline: audio in → rich structured output.

    Usage (batch):
        pipeline = AudioIntelPipeline()
        result = pipeline.process_file("recording.wav")

    Usage (streaming):
        async for chunk in pipeline.stream_file("recording.wav"):
            print(chunk.partial_transcript)
    """

    def __init__(self):
        self.vad = VADProcessor()
        self.transcriber = Transcriber()
        # Live streaming uses a faster (smaller) model to stay under real-time;
        # falls back to the same instance when the models match.
        self.stream_transcriber = (
            Transcriber(model=settings.stream_whisper_model)
            if settings.stream_whisper_model != settings.whisper_model
            else self.transcriber
        )
        self.diarizer = Diarizer()
        self.extractor = Extractor()

    def process_file(
        self,
        file_path: str,
        num_speakers: int | None = None,
    ) -> PipelineResult:
        """
        Full batch processing of an audio file.
        Runs VAD → transcription → diarization → extraction.
        """
        t_total = time.perf_counter()
        log.info("Starting batch pipeline", file=file_path)

        # 1. Load & normalize audio
        audio, sr = load_audio(file_path)
        audio_duration = len(audio) / sr

        # 2. VAD — get speech segments only
        speech_segments = self.vad.get_speech_segments(audio, sr)
        if not speech_segments:
            log.warning("No speech detected in file", file=file_path)
            return self._empty_result(audio_duration)

        # 3. Transcribe each speech segment
        all_transcript_segs: list[TranscriptSegment] = []
        total_rtf_samples = 0.0
        total_rtf_time = 0.0

        for seg in speech_segments:
            result: TranscriptResult = self.transcriber.transcribe(seg.audio, sr)
            # Adjust timestamps to be relative to the full file
            for t_seg in result.segments:
                t_seg.start_s += seg.start_s
                t_seg.end_s += seg.start_s
                all_transcript_segs.append(t_seg)

            total_rtf_samples += result.duration_s
            total_rtf_time += result.inference_time_s

        # 4. Diarization on full audio (not VAD chunks — needs full context)
        diarized = self.diarizer.diarize(audio, sr, num_speakers=num_speakers)
        all_transcript_segs = assign_speakers(all_transcript_segs, diarized)

        # 5. Build speaker segments
        speaker_segments = [
            SpeakerSegment(
                text=s.text,
                start_s=s.start_s,
                end_s=s.end_s,
                speaker=getattr(s, "speaker", "SPEAKER_UNKNOWN"),
                confidence=s.confidence,
                words=s.words,
            )
            for s in all_transcript_segs
            if s.text
        ]

        # 6. Build full transcript text (grouped by speaker turns)
        transcript_text = _build_transcript_text(speaker_segments)

        # 7. Structured extraction
        extraction = self.extractor.extract(transcript_text)

        total_time = time.perf_counter() - t_total
        rtf = total_rtf_time / total_rtf_samples if total_rtf_samples > 0 else 0.0

        log.info(
            "Batch pipeline complete",
            duration_s=round(audio_duration, 1),
            total_time_s=round(total_time, 2),
            rtf=round(rtf, 3),
            segments=len(speaker_segments),
            speakers=len({s.speaker for s in speaker_segments}),
        )

        language = result.language if all_transcript_segs else "unknown"
        lang_prob = result.language_probability if all_transcript_segs else 0.0

        return PipelineResult(
            segments=speaker_segments,
            transcript_text=transcript_text,
            language=language,
            language_probability=lang_prob,
            duration_s=audio_duration,
            total_time_s=total_time,
            rtf=rtf,
            extraction=extraction,
            speaker_count=len({s.speaker for s in speaker_segments}),
        )

    async def stream_file(
        self,
        file_path: str,
        num_speakers: int | None = None,
    ) -> AsyncGenerator[StreamingChunk, None]:
        """
        Streaming pipeline — yields chunks as they're processed.
        Enables real-time output for long recordings.
        """
        audio, sr = load_audio(file_path)
        diarized = self.diarizer.diarize(audio, sr, num_speakers=num_speakers)

        for i, chunk in enumerate(self.vad.chunk_generator(audio, sr)):
            t0 = time.perf_counter()
            result = self.transcriber.transcribe(chunk.audio, sr)
            chunk_time = time.perf_counter() - t0

            segments = assign_speakers(result.segments, diarized)
            speaker_segs = [
                SpeakerSegment(
                    text=s.text,
                    start_s=s.start_s + chunk.start_s,
                    end_s=s.end_s + chunk.start_s,
                    speaker=getattr(s, "speaker", "SPEAKER_UNKNOWN"),
                    confidence=s.confidence,
                    words=s.words,
                )
                for s in segments
                if s.text
            ]

            partial_text = _build_transcript_text(speaker_segs)
            chunk_duration = chunk.end_s - chunk.start_s
            rtf = chunk_time / chunk_duration if chunk_duration > 0 else 0.0

            yield StreamingChunk(
                chunk_index=i,
                segments=speaker_segs,
                partial_transcript=partial_text,
                start_s=chunk.start_s,
                end_s=chunk.end_s,
                rtf=rtf,
            )

    async def stream_pcm(
        self,
        frames: AsyncIterator[np.ndarray],
        sample_rate: int = 16000,
        chunk_duration_s: float | None = None,
    ) -> AsyncGenerator[StreamingChunk, None]:
        """
        Real-time streaming from a live source (e.g. a WebSocket).

        `frames` is an async iterator yielding float32 mono PCM arrays as they
        arrive over the wire. Audio is buffered until `chunk_duration_s` worth
        has accumulated, then VAD-gated and transcribed, and a StreamingChunk
        is emitted. Speaker diarization is intentionally skipped in live mode
        (pyannote needs the full recording), so segments are labeled
        SPEAKER_UNKNOWN — diarization stays in the batch path.

        Transcription/VAD are blocking and CPU-bound, so they run in a worker
        thread to keep the event loop responsive.
        """
        chunk_s = chunk_duration_s or settings.stream_chunk_s
        chunk_samples = max(1, int(chunk_s * sample_rate))

        buffer = np.empty(0, dtype=np.float32)
        elapsed_s = 0.0      # global start time of the current buffer position
        chunk_index = 0

        async for frame in frames:
            if frame is None:
                break
            if frame.size == 0:
                continue
            buffer = np.concatenate([buffer, frame.astype(np.float32, copy=False)])

            while len(buffer) >= chunk_samples:
                chunk_audio = buffer[:chunk_samples]
                buffer = buffer[chunk_samples:]
                out = await self._transcribe_live_chunk(
                    chunk_audio, sample_rate, elapsed_s, chunk_index
                )
                elapsed_s += len(chunk_audio) / sample_rate
                chunk_index += 1
                if out is not None:
                    yield out

        # Flush any trailing audio shorter than one chunk
        if len(buffer) > 0:
            out = await self._transcribe_live_chunk(
                buffer, sample_rate, elapsed_s, chunk_index
            )
            if out is not None:
                yield out

    async def _transcribe_live_chunk(
        self,
        audio: np.ndarray,
        sample_rate: int,
        offset_s: float,
        chunk_index: int,
    ) -> StreamingChunk | None:
        """
        VAD-gate + transcribe a single live chunk in a worker thread.
        Audio is normalized to 16kHz mono before any model sees it.
        Returns None when the chunk is silence or produces no text.
        """
        chunk_real_s = len(audio) / sample_rate   # real duration, before resampling

        def _work() -> TranscriptResult | None:
            norm = resample_pcm(audio, sample_rate, SAMPLE_RATE)  # → 16kHz mono float32
            speech = self.vad.get_speech_segments(norm, SAMPLE_RATE)
            if not speech:
                return None
            merged = np.concatenate([s.audio for s in speech])
            return self.stream_transcriber.transcribe(
                merged, SAMPLE_RATE, beam_size=settings.stream_beam_size
            )

        result = await asyncio.to_thread(_work)
        if result is None or not result.segments:
            return None

        speaker_segs = [
            SpeakerSegment(
                text=s.text,
                start_s=s.start_s + offset_s,
                end_s=s.end_s + offset_s,
                speaker="SPEAKER_UNKNOWN",   # diarization deferred in live mode
                confidence=s.confidence,
                words=s.words,
            )
            for s in result.segments
            if s.text
        ]
        if not speaker_segs:
            return None

        # No speaker labels live, so emit a plain joined transcript
        partial_text = " ".join(s.text for s in speaker_segs)

        return StreamingChunk(
            chunk_index=chunk_index,
            segments=speaker_segs,
            partial_transcript=partial_text,
            start_s=offset_s,
            end_s=offset_s + chunk_real_s,
            rtf=result.rtf,
        )

    def _empty_result(self, duration_s: float) -> PipelineResult:
        from core.extractor import ExtractionResult
        return PipelineResult(
            segments=[],
            transcript_text="",
            language="unknown",
            language_probability=0.0,
            duration_s=duration_s,
            total_time_s=0.0,
            rtf=0.0,
            extraction=ExtractionResult(extraction_enabled=False),
            speaker_count=0,
        )


def _build_transcript_text(segments: list[SpeakerSegment]) -> str:
    """
    Build a human-readable transcript grouped by speaker turns.
    Consecutive segments from the same speaker are merged.
    """
    if not segments:
        return ""

    lines = []
    current_speaker = None
    current_texts = []

    for seg in segments:
        if seg.speaker != current_speaker:
            if current_texts and current_speaker:
                lines.append(f"[{current_speaker}] {' '.join(current_texts)}")
            current_speaker = seg.speaker
            current_texts = [seg.text]
        else:
            current_texts.append(seg.text)

    if current_texts and current_speaker:
        lines.append(f"[{current_speaker}] {' '.join(current_texts)}")

    return "\n".join(lines)
