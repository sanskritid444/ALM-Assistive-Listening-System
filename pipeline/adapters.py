"""
Thin adapters around the five existing Member 1 modules.

Each adapter
  * imports its module lazily (TensorFlow, pyannote, ... are only imported
    when that stage is actually used),
  * loads the model once and keeps it (`load()` is idempotent),
  * calls the EXISTING function unchanged and returns its output as a dict.

No model logic is duplicated here. The adapters only give the pipeline one
predictable calling convention. See docs/API_CONTRACT.md -> "Module interfaces".

| Adapter            | Existing code used                                    | Audio it receives | Sample rate handling          |
|--------------------|-------------------------------------------------------|-------------------|-------------------------------|
| DeepFilterAdapter  | noise_reduction.deepfilter_processor.DeepFilterProcessor | original        | any -> 48 kHz output file     |
| VADAdapter         | audio_processing.vad_processor.VADProcessor           | speech source     | resamples to 16 kHz internally|
| WhisperAdapter     | models.whisper_loader.get_whisper_service             | speech source     | resamples to 16 kHz internally|
| DiarizationAdapter | audio_processing.diarization_processor.DiarizationProcessor | configurable | pyannote resamples internally |
| YAMNetAdapter      | yamnet.yamnet_processor.detect_environmental_sounds   | ORIGINAL only     | resamples to 16 kHz internally|
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:          # so `import noise_reduction...` works
    sys.path.insert(0, str(PROJECT_ROOT))

logger = logging.getLogger("alm.pipeline")


class BaseAdapter:
    """Common lazy-loading behaviour."""

    name = "base"
    description = ""

    def __init__(self) -> None:
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model if not loaded yet. Raises the module's own exception on failure."""
        with self._lock:
            if self._model is None:
                logger.info("Loading model for stage '%s' ...", self.name)
                self._model = self._create()
                logger.info("Model for stage '%s' loaded.", self.name)

    def _create(self) -> Any:  # pragma: no cover - implemented by subclasses
        raise NotImplementedError


class DeepFilterAdapter(BaseAdapter):
    name = "noise_reduction"
    description = "DeepFilterNet2 noise reduction (existing DeepFilterProcessor)"

    def _create(self):
        from noise_reduction.deepfilter_processor import DeepFilterProcessor
        return DeepFilterProcessor()

    def run(self, input_path: Path, output_path: Path) -> Dict[str, Any]:
        self.load()
        return dict(self._model.reduce_noise(input_path=input_path, output_path=output_path))


class VADAdapter(BaseAdapter):
    name = "vad"
    description = "Silero VAD (existing VADProcessor, unchanged thresholds)"

    def __init__(self, restore_torch_threads: bool = True) -> None:
        super().__init__()
        self.restore_torch_threads = restore_torch_threads

    # VADProcessor() calls torch.set_num_threads(1) for the WHOLE process (Silero
    # is fastest single-threaded). In a combined pipeline that would also slow
    # Whisper, pyannote and DeepFilterNet. So VAD loads and runs with 1 thread
    # exactly as tested, and the previous thread count is restored afterwards.
    def _single_threaded(self, fn):
        import torch
        before = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            return fn()
        finally:
            if self.restore_torch_threads:
                torch.set_num_threads(before)

    def _create(self):
        from audio_processing.vad_processor import VADProcessor
        return self._single_threaded(VADProcessor)

    def run(self, audio_path: Path) -> Dict[str, Any]:
        self.load()
        return dict(self._single_threaded(lambda: self._model.detect_speech(str(audio_path))))


class WhisperAdapter(BaseAdapter):
    name = "transcription"
    description = "Fine-tuned Whisper Small, local only (existing WhisperService singleton)"

    def _create(self):
        from models.whisper_loader import get_whisper_service
        return get_whisper_service()

    def run(self, audio_path: Path) -> Dict[str, Any]:
        self.load()
        result = self._model.transcribe_detailed(str(audio_path))
        return {
            "text": result.text,
            "audio_seconds": round(float(result.audio_seconds), 3),
            "inference_seconds": round(float(result.inference_seconds), 3),
            "num_windows": int(result.num_windows),
            "silent": bool(result.silent),
            "real_time_factor": round(float(result.real_time_factor), 4),
            "device": self._model.device_name,
        }


class DiarizationAdapter(BaseAdapter):
    name = "diarization"
    description = "pyannote/speaker-diarization-3.1 (existing DiarizationProcessor, default threshold)"

    def __init__(self, clustering_threshold: Optional[float] = None) -> None:
        super().__init__()
        # None = the model's own default, which is what the DER evaluation used.
        self.clustering_threshold = clustering_threshold

    def _create(self):
        from audio_processing.diarization_processor import DiarizationProcessor
        return DiarizationProcessor(clustering_threshold=self.clustering_threshold)

    def run(self, audio_path: Path) -> List[Dict[str, Any]]:
        self.load()
        # The existing diarize() takes the audio path only (automatic speaker count).
        return [dict(s) for s in self._model.diarize(str(audio_path))]


class YAMNetAdapter(BaseAdapter):
    name = "environmental_sounds"
    description = "Google YAMNet, 521 AudioSet classes (existing yamnet_processor)"

    def _create(self):
        from yamnet import yamnet_processor
        yamnet_processor.load_yamnet_model()     # cached by the module (lru_cache)
        yamnet_processor.load_class_names()
        return yamnet_processor

    def run(self, audio_path: Path, top_k: int) -> Dict[str, Any]:
        self.load()
        # min_confidence=0.0: always keep the raw model output. Any filtering
        # is done afterwards as a separate, clearly labelled view.
        return dict(self._model.detect_environmental_sounds(
            str(audio_path), top_k=int(top_k), min_confidence=0.0))


def default_adapters(restore_torch_threads: bool = True) -> Dict[str, BaseAdapter]:
    """One adapter per stage, keyed by stage name."""
    return {
        "noise_reduction": DeepFilterAdapter(),
        "vad": VADAdapter(restore_torch_threads=restore_torch_threads),
        "transcription": WhisperAdapter(),
        "diarization": DiarizationAdapter(),
        "environmental_sounds": YAMNetAdapter(),
    }
