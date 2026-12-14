from importlib.util import find_spec
from fastapi import APIRouter, Request
from app.core.config import get_settings

router = APIRouter()

@router.get("/health", tags=["system"])
def health(request: Request):
    """Reports backend service availability; optional model downloads can still fail on first use."""
    isl = request.app.state.isl
    whisper = request.app.state.whisper
    reasons = dict(isl.reasons)
    if not whisper.available and whisper.reason:
        reasons["audio_transcription"] = whisper.reason
    try:
        yamnet_available = find_spec("tensorflow") is not None and find_spec("tensorflow_hub") is not None
    except (ImportError, ValueError):
        yamnet_available = False
    if not yamnet_available:
        reasons["sound"] = "YAMNet dependencies are missing. Install backend/requirements-yamnet.txt; the first analysis also needs model download access."
    return {
        "status": "ok", "version": get_settings().version,
        "capabilities": {"websocket": True, "sign_predict": isl.can_predict, "text_to_sign": isl.can_map_text, "audio": whisper.available, "audio_transcription": whisper.available, "sound": yamnet_available, "emergency_email": bool(get_settings().resend_api_key and get_settings().emergency_email_from), "tts": False},
        "unavailable_reasons": reasons,
    }
