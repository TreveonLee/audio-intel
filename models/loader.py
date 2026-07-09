"""
Model registry — central place to access loaded model instances.
Prevents duplicate loading when multiple modules need the same model.
"""
from functools import lru_cache
from config import settings


@lru_cache(maxsize=1)
def get_whisper_model():
    from faster_whisper import WhisperModel
    return WhisperModel(
        model_size_or_path=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )


@lru_cache(maxsize=1)
def get_pyannote_pipeline():
    if not settings.hf_token:
        return None
    from pyannote.audio import Pipeline
    import torch
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=settings.hf_token,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pipeline.to(device)
    return pipeline
