"""Experimental YAMNet analysis for uploaded recordings and short microphone chunks."""
import importlib
import logging
import sys
import tempfile
import threading
from pathlib import Path

from fastapi import APIRouter, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.errors import ApiError

router = APIRouter(prefix="/api/sound", tags=["sound"])
log = logging.getLogger(__name__)
MAX_AUDIO_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 10 * 60
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3"}
MEMBER1_RUNTIME = Path(__file__).resolve().parents[2] / "member1_runtime"
_YAMNET_LOCK = threading.Lock()


class ModelUnavailable(RuntimeError):
    pass


def _load_yamnet():
    runtime = str(MEMBER1_RUNTIME)
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    module = importlib.import_module("yamnet.yamnet_processor")
    module.load_yamnet_model()
    module.load_class_names()
    return module


def _analyze(path: Path):
    with _YAMNET_LOCK:
        try:
            model = _load_yamnet()
        except Exception as exc:
            raise ModelUnavailable("YAMNet model runtime is not ready.") from exc
        return model.detect_environmental_sounds(str(path), 3, 0.0)


@router.post("/analyze")
async def analyze_sound(request: Request, file: UploadFile = File(...)):
    """Analyze a saved recording or one short microphone chunk with YAMNet."""
    original_name = Path(file.filename or "audio").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ApiError(422, "unsupported_audio", "Use a WAV, FLAC, OGG, or MP3 recording.")

    try:
        with tempfile.TemporaryDirectory(prefix="alm-sound-") as temp_dir:
            path = Path(temp_dir) / f"upload{suffix}"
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
                metadata = await run_in_threadpool(sf.info, str(path))
            except Exception as exc:
                raise ApiError(422, "invalid_audio", "This audio file could not be read. Try a WAV file.") from exc
            if metadata.duration > MAX_AUDIO_SECONDS:
                raise ApiError(413, "audio_too_long", "Sound analysis supports recordings up to 10 minutes.")

            try:
                result = await run_in_threadpool(_analyze, path)
                result["audio_file"] = original_name
                return result
            except ModelUnavailable as exc:
                log.exception("YAMNet could not be loaded")
                raise ApiError(
                    503,
                    "model_unavailable",
                    "YAMNet is not ready. From the backend folder install -r requirements-yamnet.txt and ensure the YAMNet model can be downloaded from TensorFlow Hub.",
                ) from exc
            except Exception as exc:
                log.exception("YAMNet sound analysis failed")
                raise ApiError(422, "audio_processing_failed", "YAMNet could not analyze this recording.") from exc
    finally:
        await file.close()
