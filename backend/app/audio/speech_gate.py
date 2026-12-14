"""Silero VAD gate for short Live Assist microphone chunks."""
from functools import lru_cache
import threading

import numpy as np


SENSITIVITY = {
    # Higher sensitivity uses a lower probability cutoff and accepts shorter speech.
    "low": {"threshold": 0.65, "min_speech_duration_ms": 350},
    "normal": {"threshold": 0.50, "min_speech_duration_ms": 250},
    "high": {"threshold": 0.35, "min_speech_duration_ms": 150},
}
SAMPLE_RATE = 16_000


class SileroSpeechGate:
    def __init__(self):
        import torch
        from silero_vad import load_silero_vad

        self._torch = torch
        self._model = load_silero_vad()
        self._lock = threading.Lock()

    def contains_speech(self, audio_path, sensitivity: str) -> tuple[bool, float]:
        from silero_vad import get_speech_timestamps
        from app.audio.models.whisper_loader import load_audio

        audio = load_audio(audio_path, target_sr=SAMPLE_RATE)
        profile = SENSITIVITY[sensitivity]
        samples = self._torch.from_numpy(np.asarray(audio, dtype=np.float32))
        with self._lock:
            self._model.reset_states()
            try:
                spans = get_speech_timestamps(
                    samples,
                    self._model,
                    sampling_rate=SAMPLE_RATE,
                    threshold=profile["threshold"],
                    min_speech_duration_ms=profile["min_speech_duration_ms"],
                    min_silence_duration_ms=100,
                    speech_pad_ms=120,
                )
            finally:
                self._model.reset_states()
        return bool(spans), len(audio) / SAMPLE_RATE


@lru_cache(maxsize=1)
def get_speech_gate() -> SileroSpeechGate:
    """Load one VAD model lazily and reuse it for Live Assist requests."""
    return SileroSpeechGate()


def detect_speech(audio_path, sensitivity: str) -> tuple[bool, float]:
    """Create the gate on the worker thread so first-load work does not block the API loop."""
    return get_speech_gate().contains_speech(audio_path, sensitivity)
