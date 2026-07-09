"""
Audio Intelligence API — entry point.

Run locally:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Or via Docker:
    docker compose up
"""
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException

from api.routes import router
from api.websocket import websocket_stream
from config import settings
from utils.logging_config import setup_logging, get_logger

log = get_logger(__name__)


def _error_response(request: Request, status_code: int, message: str) -> JSONResponse:
    """Consistent {success, data, error, latency_ms} envelope for error paths."""
    t0 = getattr(request.state, "t0", None)
    latency_ms = int((time.perf_counter() - t0) * 1000) if t0 else 0
    return JSONResponse(
        status_code=status_code,
        content={"success": False, "data": None, "error": message, "latency_ms": latency_ms},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)
    log.info(
        "Audio Intelligence API starting",
        whisper_model=settings.whisper_model,
        device=settings.whisper_device,
        port=settings.port,
    )
    yield
    log.info("Shutting down")


app = FastAPI(
    title="Audio Intelligence API",
    description=(
        "Self-hosted streaming audio transcription with speaker diarization "
        "and structured extraction. "
        "Replaces AssemblyAI/Deepgram for privacy-sensitive or cost-sensitive deployments."
    ),
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_request_timing(request: Request, call_next):
    """Stamp each request with a start time so responses can report latency_ms."""
    request.state.t0 = time.perf_counter()
    return await call_next(request)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return _error_response(request, exc.status_code, str(exc.detail))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return _error_response(request, 422, "Validation error: " + str(exc.errors()))


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled error", error=str(exc))
    return _error_response(request, 500, str(exc))

# REST routes
app.include_router(router, prefix="/api/v1", tags=["transcription"])

# WebSocket route
app.add_api_websocket_route("/ws/stream", websocket_stream)


@app.get("/", include_in_schema=False)
async def root():
    return {
        "name": "Audio Intelligence API",
        "docs": "/docs",
        "health": "/api/v1/health",
        "transcribe": "POST /api/v1/transcribe",
        "stream": "WS /ws/stream",
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=False,
    )
