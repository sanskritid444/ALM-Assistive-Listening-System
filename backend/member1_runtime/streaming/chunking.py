"""Timestamped chunking, a streaming resampler and bounded queues with a drop log."""
from __future__ import annotations

import queue
import threading
from dataclasses import dataclass
from math import gcd
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.signal import resample_poly

from .config import SAMPLE_RATE


@dataclass(frozen=True)
class AudioChunk:
    """A slice of the 16 kHz mono session timeline. Times are session seconds."""
    seq: int
    start_sample: int
    samples: np.ndarray
    sample_rate: int = SAMPLE_RATE

    @property
    def start_s(self) -> float:
        return self.start_sample / self.sample_rate

    @property
    def end_s(self) -> float:
        return (self.start_sample + len(self.samples)) / self.sample_rate

    @property
    def span(self):
        return (self.start_s, self.end_s)


def to_mono(block: np.ndarray) -> np.ndarray:
    """Average channels to mono float32; reject non-finite values."""
    a = np.asarray(block, dtype=np.float32)
    if a.ndim == 2:
        a = a.mean(axis=1)
    elif a.ndim != 1:
        raise ValueError(f"expected 1-D or 2-D audio, got shape {a.shape}")
    if a.size and not np.isfinite(a).all():
        raise ValueError("audio block contains NaN/Inf")
    return np.ascontiguousarray(a)


class StreamResampler:
    """Block-wise rational resampler with overlap-save context (no edge clicks).

    Input is consumed in multiples of `down` samples so output length is exact;
    the remainder is kept for the next call. Context samples are resampled
    again and their outputs discarded, so filter edge effects never reach the
    output. Timestamps are exact: output sample n is input time n/target_rate.
    """

    def __init__(self, source_rate: int, target_rate: int = SAMPLE_RATE, context_in: int = 640):
        self.src, self.dst = int(source_rate), int(target_rate)
        g = gcd(self.src, self.dst)
        self.up, self.down = self.dst // g, self.src // g
        k = max(1, -(-context_in // self.down))
        self._ctx_len = self.down * k
        self._ctx_out = self.up * k
        self._ctx = np.zeros(self._ctx_len, dtype=np.float32)
        self._rem = np.zeros(0, dtype=np.float32)

    def process(self, block: np.ndarray) -> np.ndarray:
        if self.up == self.down:
            return np.asarray(block, dtype=np.float32)
        x = np.concatenate([self._rem, np.asarray(block, dtype=np.float32)])
        n = (len(x) // self.down) * self.down
        self._rem = x[n:]
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        body = x[:n]
        y = resample_poly(np.concatenate([self._ctx, body]), self.up, self.down).astype(np.float32)
        out = y[self._ctx_out:self._ctx_out + (n // self.down) * self.up]
        self._ctx = body[-self._ctx_len:] if n >= self._ctx_len else np.concatenate(
            [self._ctx, body])[-self._ctx_len:]
        return out


class StreamChunker:
    """Cut a continuous sample stream into `chunk_s` windows every `hop_s`.

    Memory is bounded by one chunk. Sample-accurate start times are kept.
    """

    def __init__(self, chunk_s: float, hop_s: float, sample_rate: int = SAMPLE_RATE):
        self.sr = sample_rate
        self.chunk = int(round(chunk_s * sample_rate))
        self.hop = int(round(hop_s * sample_rate))
        if self.hop < 1 or self.hop > self.chunk:
            raise ValueError("need 0 < hop <= chunk")
        self._buf = np.zeros(0, dtype=np.float32)
        self._buf_start = 0
        self._seq = 0

    def push(self, samples: np.ndarray, start_sample: Optional[int] = None) -> List[AudioChunk]:
        if start_sample is not None and start_sample != self._buf_start + len(self._buf):
            if len(self._buf):                      # gap in the stream: never bridge it
                self._buf = np.zeros(0, dtype=np.float32)
            self._buf_start = start_sample
        self._buf = np.concatenate([self._buf, samples]) if len(self._buf) else np.asarray(samples, dtype=np.float32)
        out: List[AudioChunk] = []
        while len(self._buf) >= self.chunk:
            out.append(AudioChunk(self._seq, self._buf_start, self._buf[:self.chunk].copy(), self.sr))
            self._seq += 1
            self._buf = self._buf[self.hop:]
            self._buf_start += self.hop
        return out

    @property
    def pending_samples(self) -> int:
        return len(self._buf)


class DropLog:
    """Records every dropped span (never silent). Thread-safe, bounded history."""

    def __init__(self, keep: int = 200):
        self._lock = threading.Lock()
        self._spans: List[Dict[str, Any]] = []
        self.count = 0
        self.seconds = 0.0
        self._keep = keep

    def record(self, stage: str, start_s: float, end_s: float, reason: str) -> Dict[str, Any]:
        span = {"stage": stage, "start": round(start_s, 3), "end": round(end_s, 3), "reason": reason}
        with self._lock:
            self.count += 1
            self.seconds += max(0.0, end_s - start_s)
            self._spans.append(span)
            del self._spans[:-self._keep]
        return span

    def spans(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._spans)


class BoundedQueue:
    """queue.Queue with depth statistics and an explicit overflow policy.

    put(item, span=(start_s, end_s)) -> on overflow the OLDEST item is dropped,
    the span is recorded in the DropLog, and the dropped item is returned.
    """

    def __init__(self, name: str, maxsize: int, droplog: DropLog):
        self.name = name
        self._q: "queue.Queue[Any]" = queue.Queue(maxsize)
        self._drops = droplog
        self.peak = 0
        self.enqueued = 0
        self.dropped = 0
        self._lock = threading.Lock()

    def put(self, item: Any, span=None, block: bool = False, timeout: Optional[float] = None):
        if block:
            self._q.put(item, timeout=timeout)
            dropped = None
        else:
            dropped = None
            while True:
                try:
                    self._q.put_nowait(item)
                    break
                except queue.Full:
                    try:
                        dropped = self._q.get_nowait()
                    except queue.Empty:
                        continue
                    with self._lock:
                        self.dropped += 1
                    dspan = getattr(dropped, "span", None) or span
                    if dspan:
                        self._drops.record(self.name, dspan[0], dspan[1], "queue_full")
        with self._lock:
            self.enqueued += 1
            self.peak = max(self.peak, self._q.qsize())
        return dropped

    def get(self, timeout: Optional[float] = None):
        return self._q.get(timeout=timeout)

    def get_nowait(self):
        return self._q.get_nowait()

    def depth(self) -> int:
        return self._q.qsize()

    def stats(self) -> Dict[str, int]:
        return {"depth": self.depth(), "peak": self.peak, "enqueued": self.enqueued, "dropped": self.dropped}


class RollingAudio:
    """Last `seconds` of the 16 kHz timeline (bounded, for rolling diarization)."""

    def __init__(self, seconds: float, sample_rate: int = SAMPLE_RATE):
        self.sr = sample_rate
        self.max = int(seconds * sample_rate)
        self._buf = np.zeros(0, dtype=np.float32)
        self._start = 0
        self._lock = threading.Lock()

    def append(self, samples: np.ndarray, start_sample: int) -> None:
        with self._lock:
            if len(self._buf) and start_sample != self._start + len(self._buf):
                self._buf = np.zeros(0, dtype=np.float32)       # gap: do not splice across it
            if not len(self._buf):
                self._start = start_sample
            self._buf = np.concatenate([self._buf, samples])
            extra = len(self._buf) - self.max
            if extra > 0:
                self._buf = self._buf[extra:]
                self._start += extra

    def snapshot(self):
        with self._lock:
            return self._start / self.sr, self._buf.copy()
