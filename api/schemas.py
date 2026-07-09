"""
Pydantic request/response schemas for the API.
These are the contracts — don't break them without versioning.
"""
from pydantic import BaseModel, Field
from typing import Optional


class WordTimestamp(BaseModel):
    word: str
    start: float
    end: float
    prob: float


class TranscriptSegmentOut(BaseModel):
    text: str
    start_s: float
    end_s: float
    speaker: str
    confidence: float
    words: list[WordTimestamp] = []


class ExtractionOut(BaseModel):
    summary: str
    action_items: list[str]
    entities: list[dict]
    key_topics: list[str]
    sentiment: str
    extraction_enabled: bool


class TranscribeResponse(BaseModel):
    segments: list[TranscriptSegmentOut]
    transcript_text: str
    language: str
    language_probability: float
    duration_s: float
    total_time_s: float
    rtf: float
    extraction: ExtractionOut
    speaker_count: int


class StreamingChunkOut(BaseModel):
    chunk_index: int
    partial_transcript: str
    start_s: float
    end_s: float
    rtf: float
    segments: list[TranscriptSegmentOut]


class ApiEnvelope(BaseModel):
    """
    Consistent envelope for every REST response (success and error).
    On success: success=True, data set, error=None.
    On error:   success=False, data=None, error set.
    """
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None
    latency_ms: int


class WSEnvelope(BaseModel):
    """
    Typed envelope for every server→client WebSocket message.
    type is one of: "chunk" | "done" | "error".
    payload carries the message body (e.g. a StreamingChunkOut for "chunk").
    """
    type: str
    payload: dict
    timestamp_ms: int


class HealthResponse(BaseModel):
    status: str
    whisper_model: str
    diarization_available: bool
    extraction_available: bool
    device: str


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
