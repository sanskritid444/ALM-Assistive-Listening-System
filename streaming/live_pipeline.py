
"""Incremental live pipeline: bounded queues + background workers.

capture -> ingest() -> [raw queue] -> router (mono, 16 kHz)
    -> env chunker -> [env queue] -> YAMNet
    -> [speech queue] -> VAD segmenter -> [ASR final/partial queues]
       -> (denoise) -> Whisper
    -> rolling buffer -> rolling pyannote -> speaker timeline

Capture never waits for inference: ingest() only enqueues.
Every queue is bounded and overflow is recorded and reported as a gap event.
"""

from __future__ import annotations

import logging
import queue
import threading
import time

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional

import numpy as np

from .chunking import (
    BoundedQueue,
    DropLog,
    RollingAudio,
    StreamChunker,
    StreamResampler,
    to_mono,
)
from .config import SAMPLE_RATE, LiveConfig
from .events import EnvironmentalEventAggregator
from .speakers import SpeakerTimeline, display_label
from .speech import TranscriptAssembler, Utterance, UtteranceSegmenter


log = logging.getLogger("alm.live")
LIVE_SCHEMA_VERSION = "1.0"
_STOP = object()


@dataclass
class LiveAdapters:
    """Model callables.

    vad.prob(frame512) -> float
    vad.reset()
    asr.transcribe(samples16k) -> str
    enhancer.enhance(samples16k) -> samples16k
    diarizer.diarize(samples16k) -> [{speaker, start, end}]
    yamnet.classify(samples16k) -> [{start, end, predictions}]
    """

    vad: Any = None
    asr: Any = None
    enhancer: Any = None
    diarizer: Any = None
    yamnet: Any = None


@dataclass
class _Raw:
    block: np.ndarray
    sr: int
    start_s: float
    end_s: float

    @property
    def span(self):
        return self.start_s, self.end_s


@dataclass
class _Speech:
    samples: Optional[np.ndarray]
    start_sample: int = 0
    control: Optional[str] = None

    @property
    def span(self):
        if self.samples is None:
            return None
        return (
            self.start_sample / SAMPLE_RATE,
            (self.start_sample + len(self.samples)) / SAMPLE_RATE,
        )


@dataclass
class _Job:
    kind: str
    utt: Utterance
    created: float


class PriorityGate:
    """Give diarization priority over new Whisper/DeepFilter jobs."""

    def __init__(self):
        self._cv = threading.Condition()
        self._busy = False
        self._high_waiting = 0
        self.high_wait_s = 0.0
        self.high_acquired = 0

    def acquire(
        self,
        high: bool,
        timeout: Optional[float] = None,
    ) -> bool:
        deadline = (
            None if timeout is None
            else time.monotonic() + timeout
        )
        t0 = time.monotonic()

        with self._cv:
            if high:
                self._high_waiting += 1

            try:
                while self._busy or (
                    not high and self._high_waiting
                ):
                    left = (
                        None if deadline is None
                        else deadline - time.monotonic()
                    )

                    if left is not None and left <= 0:
                        return False

                    self._cv.wait(
                        left if left is not None else 0.5
                    )

                self._busy = True

                if high:
                    self.high_wait_s += time.monotonic() - t0
                    self.high_acquired += 1

                return True

            finally:
                if high:
                    self._high_waiting -= 1

    def release(self) -> None:
        with self._cv:
            self._busy = False
            self._cv.notify_all()


class _Metrics:
    """Thread-safe performance measurements."""

    def __init__(self):
        self._l = threading.Lock()
        self.stage: Dict[str, Dict[str, float]] = {}

    def add(
        self,
        stage: str,
        seconds: float,
        audio_s: float = 0.0,
        failed: bool = False,
    ):
        with self._l:
            d = self.stage.setdefault(
                stage,
                {
                    "calls": 0,
                    "failed": 0,
                    "seconds": 0.0,
                    "audio_seconds": 0.0,
                    "max_seconds": 0.0,
                },
            )

            d["calls"] += 1
            d["failed"] += int(failed)
            d["seconds"] += seconds
            d["audio_seconds"] += audio_s
            d["max_seconds"] = max(
                d["max_seconds"],
                seconds,
            )

    def snapshot(self):
        with self._l:
            out = {}

            for key, data in self.stage.items():
                result = dict(data)

                result["real_time_factor"] = (
                    round(
                        data["seconds"] / data["audio_seconds"],
                        3,
                    )
                    if data["audio_seconds"]
                    else None
                )

                out[key] = result

            return out


class LivePipeline:

    def __init__(
        self,
        adapters: LiveAdapters,
        config: Optional[LiveConfig] = None,
        on_event: Optional[
            Callable[[Dict[str, Any]], None]
        ] = None,
    ):
        self.cfg = config or LiveConfig.for_mode("balanced")
        self.cfg.validate()

        self.ad = adapters
        self.on_event = on_event

        self.state = "created"

        self.drops = DropLog()
        self.metrics = _Metrics()

        self.errors: List[Dict[str, Any]] = []
        self.warnings: List[str] = []

        self._elock = threading.Lock()
        self._seq = 0

        self._out = BoundedQueue(
            "output",
            self.cfg.output_queue_events,
            self.drops,
        )

        self._raw = BoundedQueue(
            "raw_audio",
            self.cfg.raw_queue_blocks,
            self.drops,
        )

        self._speech_q = BoundedQueue(
            "speech_audio",
            self.cfg.speech_queue_blocks,
            self.drops,
        )

        self._env_q = BoundedQueue(
            "environment_audio",
            self.cfg.env_queue_chunks,
            self.drops,
        )

        # Final jobs and partial previews have separate queues.
        # Final jobs are always checked first by the ASR worker.
        self._asr_q = BoundedQueue(
            "asr_final_jobs",
            self.cfg.asr_queue_items,
            self.drops,
        )

        self._asr_partial_q = BoundedQueue(
            "asr_partial_jobs",
            self.cfg.asr_queue_items,
            self.drops,
        )

        self._ing_lock = threading.Lock()

        self._src_sr: Optional[int] = None
        self._src_samples = 0

        self._t0: Optional[float] = None
        self._started_utc: Optional[str] = None

        self._audio_s16 = 0.0
        self._level_db: Optional[float] = None

        self._resampler: Optional[StreamResampler] = None
        self._expect_src: Optional[int] = None
        self._pos16 = 0

        self.rolling = RollingAudio(
            self.cfg.diar_window_s + 5
        )

        self.timeline = SpeakerTimeline(
            self.cfg.speaker_match_min_overlap_s,
            self.cfg.speaker_assign_min_coverage,
            self.cfg.speaker_overlap_min_coverage,
        )

        self.assembler = TranscriptAssembler(
            self.cfg.finals_kept
        )

        self.aggregator = EnvironmentalEventAggregator(
            self.cfg.yamnet_threshold,
            self.cfg.yamnet_safety_threshold,
            self.cfg.yamnet_min_frames,
            self.cfg.yamnet_merge_gap_s,
            self.cfg.yamnet_report_speech_labels,
        )

        self._speech_spans: List[tuple] = []

        self._gate = PriorityGate()

        self._threads: List[threading.Thread] = []

        self._pause_flag = False
        self._degraded: List[str] = []

        self._diar_skipped = 0
        self._diar_passes = 0
        self._diar_failures = 0
        self._relabelled = 0

        self._align_lock = threading.Lock()

        self._last_diar_at = 0.0
        self._last_diar_end = 0.0
        self._last_latency = None

        self._stop_evt = threading.Event()

        self.source: Any = None

    # --------------------------------------------------------------- output

    def _emit(self, ev: Dict[str, Any]) -> None:
        with self._elock:
            self._seq += 1

            ev = {
                "live_schema_version": LIVE_SCHEMA_VERSION,
                "seq": self._seq,
                "session_time_s": round(self._audio_s16, 3),
                **ev,
            }

        self._out.put(ev)

        if self.on_event:
            try:
                self.on_event(ev)
            except Exception as exc:
                self._error("on_event", exc)

    def events(
        self,
        timeout: float = 0.2,
    ) -> Iterator[Dict[str, Any]]:
        """Yield events until stopped and the output queue is empty."""

        while True:
            try:
                yield self._out.get(timeout=timeout)

            except queue.Empty:
                if (
                    self.state in ("stopped", "error")
                    and self._out.depth() == 0
                ):
                    return

    def poll(self) -> List[Dict[str, Any]]:
        out = []

        while True:
            try:
                out.append(self._out.get_nowait())
            except queue.Empty:
                return out

    def _error(
        self,
        stage: str,
        exc: BaseException,
        fatal: bool = False,
    ) -> None:
        entry = {
            "stage": stage,
            "error_type": type(exc).__name__,
            "message": str(exc)[:300],
        }

        self.errors.append(entry)
        del self.errors[:-100]

        log.error(
            "stage %s failed: %s",
            stage,
            entry["message"],
            exc_info=exc,
        )

        self._emit({
            "event_type": "error",
            "fatal": fatal,
            **entry,
        })

    # ------------------------------------------------------------- lifecycle

    def start(self) -> None:
        if self.state not in ("created", "stopped"):
            raise RuntimeError(
                f"cannot start from state {self.state}"
            )

        self._started_utc = datetime.now(
            timezone.utc
        ).isoformat(timespec="seconds")

        self._stop_evt.clear()
        self.state = "running"

        spec = [
            ("router", self._router),
        ]

        if self.cfg.enable_transcription and self.ad.vad and self.ad.asr:
            spec.extend([
                ("vad", self._vad_worker),
                ("asr", self._asr_worker),
            ])

        if self.cfg.enable_yamnet and self.ad.yamnet:
            spec.append(("env", self._env_worker))

        if self.cfg.enable_diarization and self.ad.diarizer:
            spec.append(("diar", self._diar_worker))

        self._threads = [
            threading.Thread(
                target=self._guard(name, fn),
                name=f"alm-{name}",
                daemon=True,
            )
            for name, fn in spec
        ]

        for thread in self._threads:
            thread.start()

        self._emit({
            "event_type": "status",
            "state": "running",
            "mode": self.cfg.mode,
        })

    def _guard(self, name, fn):
        def run():
            try:
                fn()
            except Exception as exc:
                self._error(name, exc, fatal=True)

        return run

    def attach_source(self, source) -> None:
        self.source = source

    def pause(self) -> None:
        if self.state != "running":
            return

        self._pause_flag = True
        self.state = "paused"

        if self.source is not None:
            self.source.pause()

        self._speech_q.put(
            _Speech(None, control="flush"),
            block=True,
            timeout=2,
        )

        self._emit({
            "event_type": "status",
            "state": "paused",
        })

    def resume(self) -> None:
        if self.state != "paused":
            return

        self._pause_flag = False
        self.state = "running"

        if self.source is not None:
            self.source.resume()

        self._emit({
            "event_type": "status",
            "state": "running",
        })

    def stop(
        self,
        drain: bool = True,
    ) -> Dict[str, Any]:
        """Stop capture and workers.

        drain=True allows queued work to finish, subject to the shutdown timeout.
        drain=False discards queued work and reports discarded spans.
        """

        if self.state in ("stopped", "created"):
            return self.status()

        self.state = "stopping"

        if self.source is not None:
            try:
                self.source.stop()
            except Exception as exc:
                self._error("source_stop", exc)

        if not drain:
            self._stop_evt.set()

            for q in (
                self._raw,
                self._speech_q,
                self._env_q,
                self._asr_q,
                self._asr_partial_q,
            ):
                while True:
                    try:
                        item = q.get_nowait()

                        span = getattr(item, "span", None)

                        if span:
                            self.drops.record(
                                q.name,
                                span[0],
                                span[1],
                                "shutdown_without_drain",
                            )

                    except queue.Empty:
                        break

        if drain:
            try:
                self._raw.put(
                    _STOP,
                    block=True,
                    timeout=2,
                )
            except queue.Full:
                self._stop_evt.set()

        deadline = (
            time.monotonic()
            + self.cfg.shutdown_timeout_s
        )

        for thread in self._threads:
            thread.join(
                max(0.1, deadline - time.monotonic())
            )

        self._stop_evt.set()

        for thread in self._threads:
            thread.join(0.5)

        alive = [
            thread.name
            for thread in self._threads
            if thread.is_alive()
        ]

        if alive:
            self.warnings.append(
                f"threads still running after shutdown timeout: {alive}"
            )

        elif (
            self.cfg.enable_diarization
            and self.ad.diarizer
            and drain
        ):
            try:
                self._diarize_once(force=True)
            except Exception as exc:
                self._error("diarization", exc)

        for ev in self.aggregator.flush():
            self._emit(ev)

        self.state = "stopped"

        self._emit({
            "event_type": "status",
            "state": "stopped",
        })

        return self.status()

    # ---------------------------------------------------------------- ingest

    def ingest(
        self,
        block: np.ndarray,
        sample_rate: int,
        block_if_full: bool = False,
    ) -> bool:
        """Called by capture. Does not run model inference."""

        if self.state != "running":
            return False

        x = to_mono(block)

        if not len(x):
            return False

        with self._ing_lock:
            if self._src_sr is None:
                self._src_sr = int(sample_rate)
                self._t0 = time.monotonic()

            elif sample_rate != self._src_sr:
                raise ValueError(
                    f"sample rate changed mid-stream "
                    f"({self._src_sr} -> {sample_rate})"
                )

            start = self._src_samples / self._src_sr
            self._src_samples += len(x)
            end = self._src_samples / self._src_sr

        rms = float(
            np.sqrt(
                np.mean(x.astype(np.float64) ** 2)
            )
        )

        self._level_db = round(
            20 * np.log10(max(rms, 1e-9)),
            1,
        )

        item = _Raw(
            x,
            int(sample_rate),
            start,
            end,
        )

        dropped = self._raw.put(
            item,
            span=item.span,
            block=block_if_full,
            timeout=30 if block_if_full else None,
        )

        if dropped is not None:
            self._emit({
                "event_type": "gap",
                "stage": "raw_audio",
                "start": round(dropped.start_s, 3),
                "end": round(dropped.end_s, 3),
                "reason": "queue_full",
            })

        return True

    # ---------------------------------------------------------------- router

    def _router(self) -> None:
        chunker = StreamChunker(
            self.cfg.env_chunk_s,
            self.cfg.env_hop_s,
        )

        while not self._stop_evt.is_set():
            try:
                item = self._raw.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is _STOP:
                break

            t0 = time.perf_counter()

            if (
                self._resampler is None
                or self._expect_src is None
            ):
                self._resampler = StreamResampler(
                    item.sr,
                    SAMPLE_RATE,
                )

                self._pos16 = int(
                    round(item.start_s * SAMPLE_RATE)
                )

            elif abs(
                item.start_s
                - self._expect_src / item.sr
            ) > 1.5 / item.sr:

                # An upstream block was dropped.
                self._resampler = StreamResampler(
                    item.sr,
                    SAMPLE_RATE,
                )

                self._pos16 = int(
                    round(item.start_s * SAMPLE_RATE)
                )

            self._expect_src = int(
                round(item.end_s * item.sr)
            )

            y = self._resampler.process(item.block)

            if not len(y):
                continue

            start16 = self._pos16
            self._pos16 += len(y)

            self._audio_s16 = (
                self._pos16 / SAMPLE_RATE
            )

            self.rolling.append(y, start16)

            if self.cfg.enable_yamnet and self.ad.yamnet:
                for ch in chunker.push(y, start16):
                    dropped = self._env_q.put(
                        ch,
                        span=ch.span,
                    )

                    if dropped is not None:
                        self._emit({
                            "event_type": "gap",
                            "stage": "environment_audio",
                            "start": round(dropped.start_s, 3),
                            "end": round(dropped.end_s, 3),
                            "reason": "queue_full",
                        })

            if self.cfg.enable_transcription and self.ad.vad:
                speech = _Speech(y, start16)

                dropped = self._speech_q.put(
                    speech,
                    span=speech.span,
                )

                if (
                    dropped is not None
                    and dropped.samples is not None
                ):
                    self._emit({
                        "event_type": "gap",
                        "stage": "speech_audio",
                        "start": round(dropped.span[0], 3),
                        "end": round(dropped.span[1], 3),
                        "reason": "queue_full",
                    })

            self.metrics.add(
                "router",
                time.perf_counter() - t0,
                len(y) / SAMPLE_RATE,
            )

            self._check_degraded()

        # Tell downstream workers that input has ended.
        for q, tail in (
            (
                self._speech_q,
                _Speech(None, control="stop"),
            ),
            (self._env_q, _STOP),
        ):
            try:
                q.put(
                    tail,
                    block=True,
                    timeout=2,
                )
            except queue.Full:
                self.warnings.append(
                    f"could not enqueue shutdown marker for {q.name}"
                )

    # -------------------------------------------------------------------- VAD

    def _vad_worker(self) -> None:
        c = self.cfg

        seg = UtteranceSegmenter(
            self.ad.vad.prob,
            getattr(self.ad.vad, "reset", None),
            c.vad_threshold,
            c.min_speech_s,
            c.min_silence_s,
            c.preroll_s,
            c.max_utterance_s,
            c.forced_split_overlap_s,
        )

        last_partial = 0.0

        while not self._stop_evt.is_set():
            try:
                item = self._speech_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if item.control == "stop":
                for utt in seg.flush():
                    self._queue_final(utt)

                # Signal the ASR worker only after all final jobs
                # from this VAD worker have been enqueued.
                try:
                    self._asr_q.put(
                        _STOP,
                        block=True,
                        timeout=self.cfg.shutdown_timeout_s,
                    )
                except queue.Full:
                    self.warnings.append(
                        "could not enqueue ASR shutdown marker"
                    )

                break

            if item.control == "flush":
                for utt in seg.flush():
                    self._queue_final(utt)

                continue

            t0 = time.perf_counter()

            utts = seg.feed(
                item.samples,
                item.start_sample,
            )

            self.metrics.add(
                "vad",
                time.perf_counter() - t0,
                len(item.samples) / SAMPLE_RATE,
            )

            for utt in utts:
                self._queue_final(utt)

            # Partial previews are checked on every VAD iteration,
            # not after the worker loop.
            if (
                c.partial_interval_s > 0
                and seg.in_speech
                and self._asr_q.depth() == 0
                and self._asr_partial_q.depth() == 0
                and time.monotonic() - last_partial
                >= c.partial_interval_s
            ):
                snap = seg.snapshot()

                if (
                    snap is not None
                    and len(snap.samples) >= SAMPLE_RATE
                ):
                    last_partial = time.monotonic()

                    dropped = self._asr_partial_q.put(
                        _Job(
                            "partial",
                            snap,
                            time.monotonic(),
                        ),
                        span=snap.span,
                    )

                    if (
                        dropped is not None
                        and hasattr(dropped, "utt")
                    ):
                        self._emit({
                            "event_type": "gap",
                            "stage": "asr_partial_jobs",
                            "start": round(
                                dropped.utt.start_s,
                                3,
                            ),
                            "end": round(
                                dropped.utt.end_s,
                                3,
                            ),
                            "reason": "queue_full",
                        })

    # ---------------------------------------------------------- final ASR jobs

    def _queue_final(self, u: Utterance) -> None:
        self._speech_spans.append(u.span)
        del self._speech_spans[:-200]

        dropped = self._asr_q.put(
            _Job(
                "final",
                u,
                time.monotonic(),
            ),
            span=u.span,
        )

        if (
            dropped is not None
            and hasattr(dropped, "utt")
        ):
            self._emit({
                "event_type": "gap",
                "stage": "asr_final_jobs",
                "start": round(
                    dropped.utt.start_s,
                    3,
                ),
                "end": round(
                    dropped.utt.end_s,
                    3,
                ),
                "reason": "queue_full",
            })

    # -------------------------------------------------------------------- ASR

    def _asr_worker(self) -> None:
        while not self._stop_evt.is_set():

            # Always check the final queue first.
            try:
                job = self._asr_q.get_nowait()
            except queue.Empty:
                job = None

            if job is _STOP:
                # All final jobs have been produced.
                # Finish any remaining previews before exiting.
                while True:
                    try:
                        partial_job = (
                            self._asr_partial_q.get_nowait()
                        )
                    except queue.Empty:
                        break

                    if partial_job is _STOP:
                        break

                    self._process_asr_job(partial_job)

                break

            if job is None:
                try:
                    job = self._asr_partial_q.get(
                        timeout=0.1
                    )
                except queue.Empty:
                    continue

            if job is _STOP:
                break

            self._process_asr_job(job)

    def _process_asr_job(self, job: _Job) -> None:
        u = job.utt

        # Do not publish a partial result after its final result.
        if (
            job.kind == "partial"
            and u.utt_id in self.assembler._final_ids
        ):
            return

        failed = False

        # Wait for the model gate. Diarization has priority.
        while not self._gate.acquire(
            high=False,
            timeout=0.5,
        ):
            if self._stop_evt.is_set():
                return

        t0 = time.perf_counter()

        try:
            audio = u.samples

            if (
                self.cfg.enable_noise_reduction
                and self.ad.enhancer is not None
            ):
                try:
                    audio = self.ad.enhancer.enhance(
                        audio
                    )
                except Exception as exc:
                    self._error(
                        "noise_reduction",
                        exc,
                    )

            text = self.ad.asr.transcribe(audio)

        except Exception as exc:
            failed = True

            self._error(
                "transcription",
                exc,
            )

            return

        finally:
            self._gate.release()

            self.metrics.add(
                "transcription",
                time.perf_counter() - t0,
                len(u.samples) / SAMPLE_RATE,
                failed,
            )

        with self._align_lock:

            if job.kind == "partial":
                ev = self.assembler.partial(
                    u.utt_id,
                    u.start_s,
                    u.end_s,
                    text,
                )

            else:
                ev = self.assembler.final(
                    u.utt_id,
                    u.start_s,
                    u.end_s,
                    text,
                    u.continues_previous,
                )

                self._last_latency = round(
                    time.monotonic() - job.created,
                    3,
                )

            if ev is not None:

                if ev["status"] == "final":
                    ev.update(
                        self.timeline.align(
                            ev["start"],
                            ev["end"],
                        )
                    )

                ev["processing_latency_s"] = round(
                    time.monotonic() - job.created,
                    3,
                )

                self._emit(ev)

        self._check_degraded()

    # ---------------------------------------------------------------- YAMNet

    def _env_worker(self) -> None:
        while not self._stop_evt.is_set():
            try:
                ch = self._env_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if ch is _STOP:
                break

            t0 = time.perf_counter()
            failed = False

            try:
                frames = self.ad.yamnet.classify(
                    ch.samples
                )

                off = ch.start_s

                shifted = [
                    {
                        "start": f["start"] + off,
                        "end": f["end"] + off,
                        "predictions": f["predictions"],
                    }
                    for f in frames
                ]

                for ev in self.aggregator.update(shifted):
                    self._emit(ev)

            except Exception as exc:
                failed = True

                self._error(
                    "environmental_sounds",
                    exc,
                )

            finally:
                self.metrics.add(
                    "environmental_sounds",
                    time.perf_counter() - t0,
                    len(ch.samples) / SAMPLE_RATE,
                    failed,
                )

    # ------------------------------------------------------------ diarization

    def _speech_seconds(
        self,
        a: float,
        b: float,
    ) -> float:
        return sum(
            max(
                0.0,
                min(b, end) - max(a, start),
            )
            for start, end in self._speech_spans
        )

    def _diar_worker(self) -> None:
        """Run periodic rolling-window speaker identification."""

        while (
            not self._stop_evt.is_set()
            and self.state not in ("stopping", "stopped")
        ):
            if self._stop_evt.wait(0.5):
                break

            due = (
                self.cfg.diar_first_s
                if self._diar_passes == 0
                else self.cfg.diar_interval_s
            )

            if self._audio_s16 - self._last_diar_at >= due:
                try:
                    self._diarize_once()
                except Exception as exc:
                    self._error(
                        "diarization",
                        exc,
                    )

    def _diarize_once(
        self,
        force: bool = False,
    ) -> None:
        """Run one rolling-window diarization pass."""

        w0, audio = self.rolling.snapshot()

        w1 = w0 + len(audio) / SAMPLE_RATE

        if (
            w1 <= self._last_diar_end + 1e-6
            and not force
        ):
            return

        if len(audio) < SAMPLE_RATE:
            return

        self._last_diar_at = self._audio_s16

        if (
            self._speech_seconds(w0, w1)
            < self.cfg.diar_min_speech_s
        ):
            self.timeline.mark_covered(w0, w1)

            self._last_diar_end = w1

            self._relabel(w0, w1)

            return

        if not self._gate.acquire(
            high=True,
            timeout=self.cfg.shutdown_timeout_s * 6,
        ):
            self._diar_skipped += 1

            self._error(
                "diarization",
                TimeoutError(
                    "could not obtain the model gate"
                ),
            )

            return

        t0 = time.perf_counter()
        failed = False
        turns = []

        try:
            turns = self.ad.diarizer.diarize(audio)

        except Exception:
            failed = True
            self._diar_failures += 1
            raise

        finally:
            self._gate.release()

            self.metrics.add(
                "diarization",
                time.perf_counter() - t0,
                len(audio) / SAMPLE_RATE,
                failed,
            )

            self._diar_passes += 1

            if failed:
                self.timeline.mark_covered(w0, w1)
                self._relabel(w0, w1)

        self._last_diar_end = w1

        new = self.timeline.update(
            w0,
            turns,
            w1,
        )

        self._emit({
            "event_type": "speaker",
            "window_start": round(w0, 3),
            "window_end": round(w1, 3),
            "turns": [
                {
                    **turn,
                    "speaker_label": display_label(
                        turn["speaker"]
                    ),
                }
                for turn in new
            ],
            "labels_are_anonymous": True,
        })

        self._relabel(w0, w1)

    def _relabel(
        self,
        w0: float,
        w1: float,
    ) -> None:
        """Re-align retained finals after diarization."""

        with self._align_lock:
            self._relabel_locked(w0, w1)

    def _relabel_locked(
        self,
        w0: float,
        w1: float,
    ) -> None:
        for f in list(self.assembler.finals):

            if f.get("speaker_status") == "assigned":
                continue

            if f["end"] <= w0:

                if f.get("speaker_status") == "pending":
                    f.update({
                        "speaker": None,
                        "speaker_label": None,
                        "speaker_status": "unknown",
                    })

                    self._relabelled += 1

                    self._emit({
                        "event_type": "speaker_assignment",
                        "segment_id": f["segment_id"],
                        "start": f["start"],
                        "end": f["end"],
                        "text": f["text"],
                        "speaker": None,
                        "speaker_label": None,
                        "speaker_status": "unknown",
                        "speaker_coverage": f.get(
                            "speaker_coverage",
                            {},
                        ),
                        "reason": "diarization_window_expired",
                    })

                continue

            if f["start"] >= w1:
                continue

            aligned = self.timeline.align(
                f["start"],
                f["end"],
            )

            if (
                aligned["speaker_status"] == "pending"
                and f["start"] < w0
            ):
                aligned["speaker_status"] = "unknown"

            if (
                aligned["speaker_status"]
                == f.get("speaker_status")
                and aligned["speaker"]
                == f.get("speaker")
            ):
                continue

            f.update(aligned)
            self._relabelled += 1

            self._emit({
                "event_type": "speaker_assignment",
                "segment_id": f["segment_id"],
                "start": f["start"],
                "end": f["end"],
                "text": f["text"],
                **aligned,
            })

    # ---------------------------------------------------------------- status

    def _check_degraded(self) -> None:
        reasons = []

        asr_depth = (
            self._asr_q.depth()
            + self._asr_partial_q.depth()
        )

        if asr_depth >= self.cfg.degraded_asr_depth:
            reasons.append("asr_backlog")

        if (
            self._t0 is not None
            and self.state == "running"
        ):
            behind = (
                time.monotonic() - self._t0
            ) - self._audio_s16

            if behind > self.cfg.degraded_behind_s:
                reasons.append("router_behind_realtime")

        if self.drops.count:
            reasons.append("audio_dropped")

        if reasons != self._degraded:
            self._degraded = reasons

            self._emit({
                "event_type": "status",
                "state": self.state,
                "degraded": bool(reasons),
                "degraded_reasons": reasons,
            })

    def status(self) -> Dict[str, Any]:
        wall = (
            time.monotonic() - self._t0
            if self._t0
            else 0.0
        )

        return {
            "state": self.state,
            "mode": self.cfg.mode,
            "started_utc": self._started_utc,

            "audio_received_s": (
                round(
                    self._src_samples / self._src_sr,
                    3,
                )
                if self._src_sr
                else 0.0
            ),

            "audio_routed_s": round(
                self._audio_s16,
                3,
            ),

            "wall_elapsed_s": round(
                wall,
                3,
            ),

            "input_level_dbfs": self._level_db,

            "queues": {
                q.name: q.stats()
                for q in (
                    self._raw,
                    self._speech_q,
                    self._env_q,
                    self._asr_q,
                    self._asr_partial_q,
                )
            },

            "dropped_chunks": self.drops.count,

            "dropped_audio_s": round(
                self.drops.seconds,
                3,
            ),

            "dropped_spans": self.drops.spans()[-10:],

            "degraded": bool(self._degraded),
            "degraded_reasons": list(self._degraded),

            "last_final_latency_s": self._last_latency,

            "diarization_skipped_busy": self._diar_skipped,

            "diarization": {
                "passes": self._diar_passes,
                "failures": self._diar_failures,
                "segments_relabelled": self._relabelled,
                "gate_wait_s": round(
                    self._gate.high_wait_s,
                    3,
                ),
            },

            "env_events_suppressed": self.aggregator.suppressed,

            "stages": self.metrics.snapshot(),

            "errors": list(self.errors[-10:]),
            "warnings": list(self.warnings),

            "threads_alive": [
                thread.name
                for thread in self._threads
                if thread.is_alive()
            ],
        }
