"""Combined offline audio analysis for an explicitly uploaded recording."""
import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.audio.member1_pipeline_service import get_pipeline, run_pipeline
from app.core.errors import ApiError

router = APIRouter(prefix="/api/audio", tags=["audio"])
log = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 10 * 60
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}


@router.post("/analyze")
async def analyze_audio(request: Request, file: UploadFile = File(...)):
    """Run noise reduction, VAD, Whisper, diarization, and YAMNet where available."""
    suffix = Path(file.filename or "audio").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ApiError(422, "unsupported_audio", "Use a WAV, FLAC, OGG, or MP3 recording.")
    try:
        with tempfile.TemporaryDirectory(prefix="alm-analysis-") as temp_dir:
            root = Path(temp_dir)
            path = root / f"upload{suffix}"
            total = 0
            with path.open("wb") as output:
                while chunk := await file.read(1024 * 1024):
                    total += len(chunk)
                    if total > MAX_AUDIO_BYTES:
                        raise ApiError(413, "audio_too_large", "Audio files must be 25 MB or smaller.")
                    output.write(chunk)
            if total == 0:
                raise ApiError(422, "empty_audio", "The uploaded audio file is empty.")
            try:
                import soundfile as sf
                info = await run_in_threadpool(sf.info, str(path))
            except Exception as exc:
                raise ApiError(422, "invalid_audio", "This audio file could not be read. Try a WAV file.") from exc
            if info.duration > MAX_AUDIO_SECONDS:
                raise ApiError(413, "audio_too_long", "Combined analysis supports recordings up to 10 minutes.")
            if request.app.state.whisper.available is False:
                # Other pipeline stages could still run, but the current user
                # action is intended to produce a combined recording analysis.
                log.info("Combined analysis requested while Whisper is unavailable")
            try:
                pipeline = get_pipeline(request.app)
                return await run_in_threadpool(run_pipeline, pipeline, path, root / "results")
            except Exception as exc:
                log.exception("Combined audio analysis failed")
                raise ApiError(422, "audio_analysis_failed", "The recording could not be analyzed. Try a WAV or MP3 file.") from exc
    finally:
        await file.close()
