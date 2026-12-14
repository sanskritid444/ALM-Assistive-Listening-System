"""Audio upload transcription using Member 1's local Whisper model."""
import logging
import tempfile
from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, File, Form, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.core.errors import ApiError

router = APIRouter(prefix="/api/audio", tags=["audio"])
log = logging.getLogger(__name__)
live_diarization = None
MAX_AUDIO_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg", ".oga", ".opus", ".mp3", ".m4a", ".aac", ".webm", ".mp4"}


def _live_manager():
    global live_diarization
    if live_diarization is None:
        from app.audio.live_diarization import LiveDiarizationManager
        live_diarization = LiveDiarizationManager()
    return live_diarization


@router.post("/live/start")
async def start_live_diarization(request: Request, speech_sensitivity: str = "normal", expected_speakers: str = "auto", speaker_labels: bool = False):
    """Start live transcription and optionally load speaker diarization."""
    whisper = request.app.state.whisper
    if not whisper.available:
        raise ApiError(503, "model_unavailable", whisper.reason or "Whisper is not available.")
    if speech_sensitivity not in {"low", "normal", "high"}:
        raise ApiError(422, "invalid_speech_sensitivity", "Speech sensitivity must be low, normal, or high.")
    if expected_speakers not in {"auto", "one"}:
        raise ApiError(422, "invalid_speaker_mode", "Speaker mode must be auto or one.")
    try:
        session_id, events = await run_in_threadpool(_live_manager().start, whisper.service, speech_sensitivity, expected_speakers, speaker_labels)
        return {"session_id": session_id, "events": events, "diarization": "enabled" if speaker_labels else "disabled"}
    except RuntimeError as exc:
        raise ApiError(409, "live_session_active", str(exc)) from exc
    except Exception as exc:
        log.exception("Live diarization could not start")
        raise ApiError(503, "diarization_unavailable", "Live speaker diarization could not load. Install backend/requirements-audio-pipeline.txt, confirm the Hugging Face access token is configured, and restart the backend.") from exc


@router.post("/live/chunk")
async def ingest_live_diarization_chunk(
    file: UploadFile = File(...),
    session_id: str = Form(...),
):
    """Queue a WAV chunk and return any newly available transcript/speaker events."""
    try:
        data = await file.read(MAX_AUDIO_BYTES + 1)
        if len(data) > MAX_AUDIO_BYTES:
            raise ApiError(413, "audio_too_large", "Live audio chunks must be 25 MB or smaller.")
        import soundfile as sf
        samples, sample_rate = sf.read(BytesIO(data), dtype="float32", always_2d=True)
        if len(samples) == 0:
            raise ApiError(422, "empty_audio", "The live audio chunk is empty.")
        result = await run_in_threadpool(_live_manager().ingest, session_id, samples, int(sample_rate))
        return result
    except ApiError:
        raise
    except KeyError as exc:
        raise ApiError(404, "live_session_missing", str(exc).strip("'")) from exc
    except Exception as exc:
        log.exception("Live audio chunk failed")
        raise ApiError(422, "invalid_live_audio", "The live audio chunk could not be read or queued.") from exc
    finally:
        await file.close()


@router.get("/live/events")
async def get_live_diarization_events(session_id: str):
    try:
        events = await run_in_threadpool(_live_manager().events, session_id)
        return {"events": events}
    except KeyError as exc:
        raise ApiError(404, "live_session_missing", str(exc).strip("'")) from exc


@router.post("/live/stop")
async def stop_live_diarization(session_id: str = Form(...)):
    try:
        return await run_in_threadpool(_live_manager().stop, session_id)
    except KeyError as exc:
        raise ApiError(404, "live_session_missing", str(exc).strip("'")) from exc


@router.post("/process")
async def process_audio(
    request: Request,
    file: UploadFile = File(...),
    speech_sensitivity: str | None = Form(default=None),
):
    """Transcribe one uploaded recording; the temporary upload is deleted after processing."""
    whisper = request.app.state.whisper
    if not whisper.available:
        raise ApiError(503, "model_unavailable", whisper.reason or "Whisper is not available.")

    suffix = Path(file.filename or "audio").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ApiError(422, "unsupported_audio", "Use WAV, FLAC, OGG, MP3, M4A, AAC, WEBM, or MP4 audio.")
    if speech_sensitivity is not None and speech_sensitivity not in {"low", "normal", "high"}:
        raise ApiError(422, "invalid_speech_sensitivity", "Speech sensitivity must be low, normal, or high.")

    try:
        with tempfile.TemporaryDirectory(prefix="alm-audio-") as temp_dir:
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
                if speech_sensitivity is not None:
                    try:
                        from app.audio.speech_gate import detect_speech

                        contains_speech, audio_seconds = await run_in_threadpool(
                            detect_speech, path, speech_sensitivity
                        )
                    except Exception as exc:
                        log.exception("Live Assist speech detection failed")
                        raise ApiError(
                            503,
                            "speech_detection_unavailable",
                            "Voice activity detection is unavailable. Install backend/requirements-audio.txt and restart the backend.",
                        ) from exc
                    if not contains_speech:
                        return {
                            "transcript": "",
                            "audio_seconds": audio_seconds,
                            "inference_seconds": 0,
                            "real_time_factor": 0,
                            "silent": True,
                            "timing_available": False,
                            "speech_detected": False,
                            "speech_sensitivity": speech_sensitivity,
                        }
                result = await run_in_threadpool(whisper.transcribe, path)
                if speech_sensitivity is not None:
                    result["speech_detected"] = True
                    result["speech_sensitivity"] = speech_sensitivity
                return result
            except ApiError:
                raise
            except Exception as exc:
                log.exception("Audio transcription failed")
                raise ApiError(422, "audio_processing_failed", "The audio could not be decoded or transcribed. Try a WAV or MP3 file.") from exc
    finally:
        await file.close()
