"""Real-model adapters for the live pipeline. Each wraps EXISTING project code and
imports its heavy library lazily. Not exercised in the cloud sandbox (models unavailable
there); see docs/LIVE_ARCHITECTURE.md -> "Verification status"."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.signal import resample_poly

from .config import SAMPLE_RATE, YAMNET_HOP_S, YAMNET_PATCH_S

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def validate_yamnet_waveform(x: np.ndarray) -> np.ndarray:
    """YAMNet expects mono float32 16 kHz in [-1, 1] with >= 0.96 s. Raises ValueError otherwise."""
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"YAMNet waveform must be 1-D mono, got shape {a.shape}")
    if len(a) < int(YAMNET_PATCH_S * SAMPLE_RATE):
        raise ValueError(f"YAMNet needs >= {YAMNET_PATCH_S}s ({int(YAMNET_PATCH_S * SAMPLE_RATE)} samples), got {len(a)}")
    a = a.astype(np.float32, copy=False)
    if not np.isfinite(a).all():
        raise ValueError("YAMNet waveform contains NaN/Inf")
    peak = float(np.max(np.abs(a)))
    if peak > 1.0:
        a = a / peak            # keep within [-1, 1] without clipping
    return a


class SileroVADStream:
    """Frame probability from the Silero model (state kept by the model between frames)."""

    def __init__(self):
        import torch
        from silero_vad import load_silero_vad
        self._torch = torch
        self.model = load_silero_vad()

    def prob(self, frame: np.ndarray) -> float:
        with self._torch.inference_mode():
            return float(self.model(self._torch.from_numpy(np.asarray(frame, dtype=np.float32)), SAMPLE_RATE).item())

    def reset(self) -> None:
        self.model.reset_states()


class WhisperASR:
    """Existing fine-tuned Whisper service (local files only)."""

    def __init__(self):
        from models.whisper_loader import get_whisper_service
        self.service = get_whisper_service()

    def transcribe(self, samples: np.ndarray) -> str:
        return self.service.transcribe_array(np.asarray(samples, dtype=np.float32), SAMPLE_RATE)


class DeepFilterEnhancer:
    """Per-utterance DeepFilterNet2 (reuses the model held by the existing processor)."""

    def __init__(self):
        from noise_reduction.deepfilter_processor import DeepFilterProcessor
        self.proc = DeepFilterProcessor()

    def enhance(self, samples: np.ndarray) -> np.ndarray:
        import torch
        from df.enhance import enhance
        sr = self.proc.sample_rate
        up = resample_poly(samples.astype(np.float32), sr // SAMPLE_RATE, 1).astype(np.float32)
        out = enhance(self.proc.model, self.proc.df_state, torch.from_numpy(up).unsqueeze(0))
        y = out.squeeze(0).cpu().numpy()
        y = resample_poly(y, 1, sr // SAMPLE_RATE).astype(np.float32)
        n = len(samples)
        return np.clip(np.pad(y, (0, max(0, n - len(y))))[:n], -1.0, 1.0)


class PyannoteDiarizer:
    """Existing DiarizationProcessor pipeline applied to an in-memory window."""

    def __init__(self):
        # The backend's saved-recording integration provides a soundfile-backed
        # compatibility facade for TorchAudio 2.11+, which removed AudioMetaData.
        # Apply it before importing pyannote, whose annotations reference that API.
        from app.audio.member1_pipeline_service import _patch_torchaudio_io
        _patch_torchaudio_io()
        from audio_processing.diarization_processor import DiarizationProcessor
        self.proc = DiarizationProcessor()
        self.num_speakers = None

    def diarize(self, samples: np.ndarray) -> List[Dict[str, Any]]:
        import torch
        wav = torch.from_numpy(np.asarray(samples, dtype=np.float32)).unsqueeze(0)
        options = {"num_speakers": self.num_speakers} if self.num_speakers else {}
        result = self.proc.pipeline({"waveform": wav, "sample_rate": SAMPLE_RATE}, **options)
        return [{"speaker": spk, "start": float(t.start), "end": float(t.end)}
                for t, _, spk in result.itertracks(yield_label=True)]


class YAMNetStream:
    """Existing function-based YAMNet module, applied to in-memory chunks of the ORIGINAL audio."""

    def __init__(self, top_k: int = 5):
        from yamnet import yamnet_processor
        self.mod = yamnet_processor
        self.model = yamnet_processor.load_yamnet_model()
        self.names = yamnet_processor.load_class_names()
        self.top_k = top_k

    def classify(self, samples: np.ndarray) -> List[Dict[str, Any]]:
        x = validate_yamnet_waveform(samples)
        scores = self.model(x)[0].numpy()
        frames = []
        for i, s in enumerate(scores):
            idx = np.argsort(s)[::-1][:self.top_k]
            frames.append({"start": i * YAMNET_HOP_S, "end": i * YAMNET_HOP_S + YAMNET_PATCH_S,
                           "predictions": [{"sound": self.names[int(j)], "confidence": float(s[j])} for j in idx]})
        return frames


def build_real_adapters(cfg) -> "LiveAdapters":
    from .live_pipeline import LiveAdapters
    a = LiveAdapters()
    if cfg.enable_transcription:
        a.vad, a.asr = SileroVADStream(), WhisperASR()
        if cfg.enable_noise_reduction:
            a.enhancer = DeepFilterEnhancer()
    if cfg.enable_diarization:
        a.diarizer = PyannoteDiarizer()
    if cfg.enable_yamnet:
        a.yamnet = YAMNetStream()
    return a
