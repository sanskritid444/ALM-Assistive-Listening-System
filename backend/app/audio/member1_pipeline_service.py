"""Adapter for Member 1's saved-recording pipeline using ALM's shared models."""
import importlib
import sys
import threading
from pathlib import Path
from typing import NamedTuple

RUNTIME = Path(__file__).resolve().parents[2] / "member1_runtime"
_pipeline_lock = threading.Lock()
_creation_lock = threading.Lock()


class _SharedWhisperAdapter:
    """Use the WhisperService already owned by the FastAPI application."""
    def __init__(self, whisper_adapter):
        self.whisper_adapter = whisper_adapter

    def load(self):
        if not self.whisper_adapter.available:
            raise RuntimeError(self.whisper_adapter.reason or "Whisper is unavailable")

    def run(self, audio_path):
        self.load()
        service = self.whisper_adapter.service
        result = service.transcribe_detailed(str(audio_path))
        return {
            "text": result.text,
            "audio_seconds": round(float(result.audio_seconds), 3),
            "inference_seconds": round(float(result.inference_seconds), 3),
            "num_windows": int(result.num_windows),
            "silent": bool(result.silent),
            "real_time_factor": round(float(result.real_time_factor), 4),
            "device": service.device_name,
        }


class _AudioMetadata(NamedTuple):
    sample_rate: int
    num_frames: int
    num_channels: int
    bits_per_sample: int
    encoding: str


class _SoundFileAudioCompat:
    """Small torchaudio I/O facade for DeepFilterNet 0.5.x on TorchAudio 2.11+."""
    @staticmethod
    def info(path, **_kwargs):
        import soundfile as sf
        info = sf.info(path)
        return _AudioMetadata(info.samplerate, info.frames, info.channels, 0, info.subtype)

    @staticmethod
    def load(path, channels_first=True, **_kwargs):
        import numpy as np
        import soundfile as sf
        import torch
        audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
        if channels_first:
            audio = audio.T
        return torch.from_numpy(np.ascontiguousarray(audio)), sample_rate

    @staticmethod
    def save(path, audio, sample_rate, **_kwargs):
        import soundfile as sf
        audio = audio.detach().cpu().numpy()
        if audio.ndim == 2:
            audio = audio.T
        sf.write(path, audio, sample_rate)

    @staticmethod
    def list_audio_backends():
        return ["soundfile"]


def _patch_torchaudio_io():
    """Bridge the old torchaudio.info/load API expected by Member 1 and pyannote."""
    import torchaudio
    torchaudio.AudioMetaData = _AudioMetadata
    torchaudio.list_audio_backends = _SoundFileAudioCompat.list_audio_backends
    torchaudio.info = _SoundFileAudioCompat.info
    torchaudio.load = _SoundFileAudioCompat.load
    torchaudio.save = _SoundFileAudioCompat.save


def _deepfilter_processor_class():
    """Load Member 1's processor with a narrow I/O bridge, leaving global torchaudio alone."""
    _patch_torchaudio_io()
    try:
        importlib.import_module("torchaudio.backend.common")
    except ModuleNotFoundError:
        import types
        backend = types.ModuleType("torchaudio.backend")
        common = types.ModuleType("torchaudio.backend.common")
        common.AudioMetaData = _AudioMetadata
        backend.common = common
        sys.modules["torchaudio.backend"] = backend
        sys.modules["torchaudio.backend.common"] = common
    io_module = importlib.import_module("df.io")
    io_module.ta = _SoundFileAudioCompat
    module = importlib.import_module("noise_reduction.deepfilter_processor")
    return module.DeepFilterProcessor


class _DeepFilterCompatAdapter:
    name = "noise_reduction"

    def __init__(self):
        self._processor = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._processor is None:
                self._processor = _deepfilter_processor_class()()

    def run(self, input_path, output_path):
        self.load()
        return dict(self._processor.reduce_noise(input_path=input_path, output_path=output_path))


def create_pipeline(whisper_adapter):
    runtime = str(RUNTIME)
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    module = importlib.import_module("pipeline.audio_pipeline")
    return module.AudioPipeline(adapters={
        "transcription": _SharedWhisperAdapter(whisper_adapter),
        "noise_reduction": _DeepFilterCompatAdapter(),
    })


def get_pipeline(app):
    with _creation_lock:
        pipeline = getattr(app.state, "member1_pipeline", None)
        if pipeline is None:
            pipeline = create_pipeline(app.state.whisper)
            app.state.member1_pipeline = pipeline
        return pipeline


def run_pipeline(pipeline, audio_path, output_dir):
    # AudioPipeline serializes its own runs. This lock also protects shared
    # model adapters if multiple API requests arrive at once.
    with _pipeline_lock:
        _patch_torchaudio_io()
        return pipeline.run(audio_path, output_dir=output_dir).data
