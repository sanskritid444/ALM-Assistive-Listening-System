"""Audio sources: real microphone (sounddevice) and an array/file simulator."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

log = logging.getLogger("alm.live.source")


def _sd():
    try:
        import sounddevice as sd            # optional dependency, imported lazily
    except Exception as exc:                # ImportError or missing PortAudio
        raise RuntimeError(
            "Microphone capture needs the 'sounddevice' package (pip install sounddevice==0.5.1). "
            f"Import failed: {exc}") from exc
    return sd


def list_input_devices() -> List[Dict[str, Any]]:
    sd = _sd()
    default = sd.default.device[0] if sd.default.device else None
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append({"index": i, "name": d["name"], "channels": d["max_input_channels"],
                        "default_sample_rate": int(d["default_samplerate"]), "is_default": i == default})
    return out


class MicrophoneSource:
    """Captures from an input device and pushes blocks to `sink.ingest` (non-blocking).

    Format: float32, mono (channels averaged by the pipeline), device default sample
    rate (resampled to 16 kHz downstream). A monitor thread detects a dead stream
    (e.g. unplugged device) and tries to reopen it `max_reconnects` times.
    """

    def __init__(self, sink, device: Optional[Any] = None, samplerate: Optional[int] = None, channels: int = 1,
                 block_s: float = 0.1, max_reconnects: int = 5, retry_delay_s: float = 1.0):
        self.sink, self.device, self.channels = sink, device, channels
        self.samplerate, self.block_s = samplerate, block_s
        self.max_reconnects, self.retry_delay = max_reconnects, retry_delay_s
        self._stream = None
        self._stop = threading.Event()
        self._paused = False
        self._mon: Optional[threading.Thread] = None
        self.overflows = 0
        self.reconnects = 0
        self.device_name: Optional[str] = None

    def _open(self):
        sd = _sd()
        info = sd.query_devices(self.device, "input")
        sr = int(self.samplerate or info["default_samplerate"])
        self.device_name, self._sr = info["name"], sr
        ch = min(self.channels, int(info["max_input_channels"])) or 1
        self._stream = sd.InputStream(device=self.device, samplerate=sr, channels=ch, dtype="float32",
                                      blocksize=int(sr * self.block_s), callback=self._cb)
        self._stream.start()

    def _cb(self, indata, frames, time_info, status):
        if status:
            if status.input_overflow:
                self.overflows += 1
            log.warning("audio status: %s", status)
        if not self._paused:
            self.sink.ingest(indata.copy(), self._sr)

    def start(self):
        self._stop.clear()
        self._open()
        self._mon = threading.Thread(target=self._monitor, name="alm-mic-monitor", daemon=True)
        self._mon.start()

    def _monitor(self):
        while not self._stop.wait(0.5):
            if self._stream is not None and not self._stream.active and not self._paused:
                self.sink._emit({"event_type": "error", "stage": "microphone", "fatal": False,
                                 "error_type": "DeviceDisconnected", "message": "input stream stopped; reconnecting"})
                if not self._reconnect():
                    self.sink._emit({"event_type": "error", "stage": "microphone", "fatal": True,
                                     "error_type": "DeviceLost", "message": "could not reopen the microphone"})
                    return

    def _reconnect(self) -> bool:
        for _ in range(self.max_reconnects):
            if self._stop.wait(self.retry_delay):
                return False
            try:
                self._close()
                self._open()
                self.reconnects += 1
                return True
            except Exception as exc:
                log.warning("reconnect failed: %s", exc)
        return False

    def _close(self):
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.stop()
            finally:
                s.close()

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def stop(self):
        self._stop.set()
        self._close()
        if self._mon is not None and self._mon is not threading.current_thread():
            self._mon.join(2)


class ArraySource:
    """Feeds a recording to the pipeline as if it were a microphone (incremental blocks)."""

    def __init__(self, sink, samples: np.ndarray, sample_rate: int, block_s: float = 0.1,
                 realtime: bool = False, speed: float = 1.0):
        self.sink, self.x, self.sr = sink, samples, int(sample_rate)
        self.speed = float(speed)                  # with realtime=True: 1.0 = real time, 4.0 = four times faster
        self.block = max(1, int(block_s * self.sr))
        self.realtime = realtime
        self._stop = threading.Event()
        self._run = threading.Event()
        self._run.set()
        self._t: Optional[threading.Thread] = None
        self.finished = threading.Event()

    def start(self):
        self._t = threading.Thread(target=self._loop, name="alm-array-source", daemon=True)
        self._t.start()

    def _loop(self):
        t0 = time.monotonic()
        sent = 0
        for i in range(0, len(self.x), self.block):
            if self._stop.is_set():
                break
            self._run.wait()
            blk = self.x[i:i + self.block]
            self.sink.ingest(blk, self.sr, block_if_full=not self.realtime)
            sent += len(blk)
            if self.realtime:
                delay = sent / self.sr / self.speed - (time.monotonic() - t0)
                if delay > 0:
                    self._stop.wait(delay)
        self.finished.set()

    def pause(self):
        self._run.clear()

    def resume(self):
        self._run.set()

    def stop(self):
        self._stop.set()
        self._run.set()
        if self._t is not None and self._t is not threading.current_thread():
            self._t.join(5)
