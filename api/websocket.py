"""
WebSocket endpoint for real-time streaming transcription.

Two modes, selected by the first message the client sends:

All server→client messages use a typed envelope:
    {"type": "chunk"|"done"|"error", "payload": {...}, "timestamp_ms": int}
For "chunk", payload is a StreamingChunkOut. Incoming PCM is normalized to
16kHz mono before any model sees it, so clients may send other sample rates
by declaring them in the "start" message.

1. Live PCM (real-time):
     Client → Server: binary frames of raw PCM float32, mono
                      (optionally preceded by JSON {"type":"start","sample_rate":16000})
     Client → Server: JSON {"type":"stop"} to finish (or just disconnect)
     Server → Client: envelope("chunk", StreamingChunkOut) per buffered chunk,
                      then envelope("done", {"total_chunks":int,"avg_rtf":float})
     Note: speaker diarization is skipped in live mode (segments are SPEAKER_UNKNOWN).

2. File replay (chunks a local file, includes diarization):
     Client → Server: JSON {"type":"file","path":"/path/to/file.wav"}
     Server → Client: envelope("chunk", ...) per chunk, then envelope("done", ...)

Live client example (Python):
    ws = await websockets.connect("ws://localhost:8000/ws/stream")
    await ws.send(json.dumps({"type": "start", "sample_rate": 16000}))
    await ws.send(pcm_float32_bytes)        # repeat as audio is captured
    await ws.send(json.dumps({"type": "stop"}))
"""
import json
import time
import asyncio
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from core.pipeline import AudioIntelPipeline, StreamingChunk
from api.schemas import StreamingChunkOut, WSEnvelope
from utils.logging_config import get_logger

log = get_logger(__name__)

_pipeline = AudioIntelPipeline()


def _envelope(msg_type: str, payload: dict) -> dict:
    """Wrap an outbound message in the typed {type, payload, timestamp_ms} envelope."""
    return WSEnvelope(
        type=msg_type,
        payload=payload,
        timestamp_ms=int(time.time() * 1000),
    ).model_dump()


def _chunk_to_out(chunk: StreamingChunk) -> StreamingChunkOut:
    """Map an internal StreamingChunk to the wire schema."""
    return StreamingChunkOut(
        chunk_index=chunk.chunk_index,
        partial_transcript=chunk.partial_transcript,
        start_s=chunk.start_s,
        end_s=chunk.end_s,
        rtf=chunk.rtf,
        segments=[
            {
                "text": s.text,
                "start_s": s.start_s,
                "end_s": s.end_s,
                "speaker": s.speaker,
                "confidence": s.confidence,
                "words": s.words,
            }
            for s in chunk.segments
        ],
    )


async def websocket_stream(websocket: WebSocket):
    """
    WebSocket handler for streaming transcription.
    Registered in main.py as app.add_api_websocket_route("/ws/stream", ...)
    """
    await websocket.accept()
    log.info("WebSocket connection established", client=str(websocket.client))

    try:
        first = await websocket.receive()

        # Disconnect before any data
        if first.get("type") == "websocket.disconnect":
            return

        # Binary first frame → live PCM mode, carry that frame in
        if first.get("bytes") is not None:
            await _handle_live_stream(websocket, {}, first_frame=first["bytes"])
            return

        # Text first message → JSON control
        if first.get("text") is not None:
            msg = json.loads(first["text"])
            mtype = msg.get("type")

            if mtype == "file":
                await _handle_file_stream(websocket, msg)
            elif mtype == "start":
                await _handle_live_stream(websocket, msg, first_frame=None)
            else:
                await websocket.send_json(_envelope(
                    "error",
                    {"message": f"Unknown message type: {mtype}. Expected 'file' or 'start'."},
                ))
            return

    except WebSocketDisconnect:
        log.info("WebSocket client disconnected")
    except json.JSONDecodeError:
        await _safe_send(websocket, _envelope("error", {"message": "Invalid JSON"}))
    except Exception as e:
        log.error("WebSocket error", error=str(e))
        await _safe_send(websocket, _envelope("error", {"message": str(e)}))
    finally:
        log.info("WebSocket connection closed")


async def _handle_file_stream(websocket: WebSocket, msg: dict):
    """Stream a local file in chunks (full pipeline, includes diarization)."""
    file_path = msg.get("path")
    if not file_path:
        await websocket.send_json(_envelope("error", {"message": "Missing 'path'"}))
        return

    num_speakers = msg.get("num_speakers")
    total_rtf_sum = 0.0
    chunk_count = 0

    async for chunk in _pipeline.stream_file(file_path, num_speakers=num_speakers):
        await websocket.send_json(_envelope("chunk", _chunk_to_out(chunk).model_dump()))
        total_rtf_sum += chunk.rtf
        chunk_count += 1

    avg_rtf = total_rtf_sum / chunk_count if chunk_count > 0 else 0.0
    await websocket.send_json(_envelope("done", {
        "total_chunks": chunk_count,
        "avg_rtf": round(avg_rtf, 3),
    }))


async def _handle_live_stream(websocket: WebSocket, cfg: dict, first_frame: bytes | None):
    """
    Real-time transcription from live PCM frames.
    A background task drains the socket into a queue; the pipeline consumes it.
    """
    sample_rate = int(cfg.get("sample_rate", 16000))
    queue: asyncio.Queue = asyncio.Queue()

    if first_frame is not None:
        queue.put_nowait(_decode_pcm(first_frame))

    async def receiver():
        """Pull frames off the socket until stop/disconnect, then signal end."""
        try:
            while True:
                m = await websocket.receive()
                if m.get("type") == "websocket.disconnect":
                    break
                if m.get("bytes") is not None:
                    await queue.put(_decode_pcm(m["bytes"]))
                elif m.get("text") is not None:
                    ctrl = json.loads(m["text"])
                    if ctrl.get("type") in ("stop", "done"):
                        break
        except WebSocketDisconnect:
            pass
        except Exception as e:  # noqa: BLE001 - surface, then end the stream cleanly
            log.error("Live receiver error", error=str(e))
        finally:
            await queue.put(None)  # sentinel: no more frames

    async def frames():
        while True:
            f = await queue.get()
            if f is None:
                break
            yield f

    recv_task = asyncio.create_task(receiver())
    total_rtf_sum = 0.0
    chunk_count = 0
    try:
        async for chunk in _pipeline.stream_pcm(frames(), sample_rate=sample_rate):
            await websocket.send_json(_envelope("chunk", _chunk_to_out(chunk).model_dump()))
            total_rtf_sum += chunk.rtf
            chunk_count += 1

        avg_rtf = total_rtf_sum / chunk_count if chunk_count > 0 else 0.0
        await _safe_send(websocket, _envelope("done", {
            "total_chunks": chunk_count,
            "avg_rtf": round(avg_rtf, 3),
        }))
    finally:
        recv_task.cancel()


def _decode_pcm(data: bytes) -> np.ndarray:
    """Decode raw little-endian float32 PCM bytes into a numpy array."""
    return np.frombuffer(data, dtype=np.float32).copy()


async def _safe_send(websocket: WebSocket, payload: dict):
    """Send JSON, swallowing errors if the socket is already gone."""
    try:
        await websocket.send_json(payload)
    except Exception:
        pass
