"""One active live diarization session backed by Member 1's streaming pipeline."""
from __future__ import annotations

import importlib
import gc
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

RUNTIME = Path(__file__).resolve().parents[2] / "member1_runtime"


class _SharedWhisper:
    def __init__(self, service):
        self.service = service

    def transcribe(self, samples):
        result = self.service.transcribe_array(np.asarray(samples, dtype=np.float32), 16_000)
        return result.text if hasattr(result, "text") else str(result)


class LiveDiarizationManager:
    """Keeps model adapters reusable and limits this local app to one live session."""
    def __init__(self):
        self._lock = threading.RLock()
        self._session_id: str | None = None
        self._pipeline: Any = None
        self._base_adapters: Any = None
        self._diarizer: Any = None

    def _release_diarizer(self):
        self._diarizer = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _load_adapters(self, whisper_service, sensitivity, expected_speakers, speaker_labels):
        if str(RUNTIME) not in sys.path:
            sys.path.insert(0, str(RUNTIME))
        streaming = importlib.import_module("streaming.live_pipeline")
        config_module = importlib.import_module("streaming.config")
        adapters_module = importlib.import_module("streaming.live_adapters")
        if self._base_adapters is None:
            self._base_adapters = streaming.LiveAdapters(
                vad=adapters_module.SileroVADStream(),
                asr=_SharedWhisper(whisper_service),
            )
        if speaker_labels and self._diarizer is None:
            self._diarizer = adapters_module.PyannoteDiarizer()
        if speaker_labels:
            self._diarizer.num_speakers = 1 if expected_speakers == "one" else None
        adapters = streaming.LiveAdapters(
            vad=self._base_adapters.vad,
            asr=self._base_adapters.asr,
            diarizer=self._diarizer if speaker_labels else None,
        )
        diar_window_s = 12.0 if expected_speakers == "one" else 20.0
        cfg = config_module.LiveConfig(
            mode="balanced",
            enable_yamnet=False,
            enable_transcription=True,
            enable_diarization=speaker_labels,
            vad_threshold={"low": 0.65, "normal": 0.5, "high": 0.35}[sensitivity],
            diar_window_s=diar_window_s,
            diar_first_s=10.0,
            diar_interval_s=30.0,
            diar_min_speech_s=1.0 if expected_speakers == "one" else 1.5,
            partial_interval_s=0.0,
            min_silence_s=0.45,
        )
        return streaming.LivePipeline, cfg, adapters

    def start(self, whisper_service, sensitivity="normal", expected_speakers="auto", speaker_labels=False):
        with self._lock:
            if self._pipeline is not None and self._pipeline.state in {"running", "stopping"}:
                # Only one capture session is supported. A fresh explicit Start
                # replaces an orphan left behind after a browser reload/close.
                old_pipeline = self._pipeline
                had_diarization = old_pipeline.cfg.enable_diarization
                old_pipeline.stop(drain=False)
                self._pipeline = None
                self._session_id = None
                if had_diarization:
                    del old_pipeline
                    self._release_diarizer()
            pipeline_cls, cfg, adapters = self._load_adapters(whisper_service, sensitivity, expected_speakers, speaker_labels)
            pipeline = pipeline_cls(adapters, cfg)
            pipeline.start()
            session_id = uuid.uuid4().hex
            self._pipeline, self._session_id = pipeline, session_id
            return session_id, pipeline.poll()

    def _get(self, session_id):
        if self._pipeline is None or session_id != self._session_id:
            raise KeyError("This live audio session has expired. Start listening again.")
        return self._pipeline

    def ingest(self, session_id, samples, sample_rate):
        with self._lock:
            pipeline = self._get(session_id)
            accepted = pipeline.ingest(samples, sample_rate)
            return {"accepted": accepted, "events": pipeline.poll()}

    def events(self, session_id):
        with self._lock:
            pipeline = self._get(session_id)
            return pipeline.poll()

    def stop(self, session_id):
        with self._lock:
            pipeline = self._get(session_id)
        status = pipeline.stop(drain=True)
        events = pipeline.poll()
        had_diarization = pipeline.cfg.enable_diarization
        with self._lock:
            if self._session_id == session_id:
                self._session_id = None
                self._pipeline = None
        if had_diarization:
            del pipeline
            self._release_diarizer()
        return {"status": status, "events": events}
