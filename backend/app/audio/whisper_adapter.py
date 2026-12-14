"""Lifecycle wrapper for Member 1's local Whisper transcription service."""
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.audio.models.whisper_loader import WhisperService

log = logging.getLogger(__name__)


class WhisperAdapter:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.service: Any = None
        self.reason: str | None = None
        self._load_lock = threading.Lock()

    @property
    def available(self) -> bool:
        return self.service is not None

    def load(self) -> None:
        """Load the large model once at startup; leave the API usable if unavailable."""
        with self._load_lock:
            if self.service is not None:
                return
            try:
                from app.audio.models.whisper_loader import WhisperService

                self.service = WhisperService(model_dir=self.model_dir)
                log.info("Whisper loaded from %s on %s", self.model_dir, self.service.device)
                self.reason = None
            except Exception as exc:
                detail = str(exc)
                if "transformers" in detail.lower() and "not installed" in detail.lower():
                    detail = "Transformers is missing. From the backend folder run: python -m pip install -r requirements.txt -r requirements-audio.txt"
                self.reason = f"Whisper could not be loaded: {detail}"
                log.warning(self.reason)

    def transcribe(self, audio_path: Path) -> dict:
        if self.service is None:
            raise RuntimeError(self.reason or "Whisper is unavailable.")
        result = self.service.transcribe_detailed(audio_path)
        return {
            "transcript": result.text,
            "audio_seconds": result.audio_seconds,
            "inference_seconds": result.inference_seconds,
            "real_time_factor": result.real_time_factor,
            "silent": result.silent,
            "timing_available": False,
        }
