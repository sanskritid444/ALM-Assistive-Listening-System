"""Streaming VAD segmentation and partial/final transcript assembly."""
from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

from .config import SAMPLE_RATE, VAD_FRAME


@dataclass
class Utterance:
    utt_id: int
    start_sample: int
    samples: np.ndarray
    forced_split: bool = False           # ended by the max-length rule, not by silence
    continues_previous: bool = False     # starts with overlap audio of the previous utterance
    overlap_s: float = 0.0
    sr: int = SAMPLE_RATE

    @property
    def start_s(self) -> float:
        return self.start_sample / self.sr

    @property
    def end_s(self) -> float:
        return (self.start_sample + len(self.samples)) / self.sr

    @property
    def span(self):
        return (self.start_s, self.end_s)


class UtteranceSegmenter:
    """Frame-by-frame speech/silence state machine with hysteresis and pre-roll.

    `vad_fn(frame512) -> probability`. Start of speech is kept (pre-roll), the
    end gets `min_silence_s` of context trimmed to a short tail, and very long
    speech is split at `max_utterance_s` with `overlap_s` of shared audio.
    A gap in the incoming timeline ends the current utterance (audio is never
    stitched across missing samples).
    """

    def __init__(self, vad_fn: Callable[[np.ndarray], float], reset_fn: Optional[Callable[[], None]] = None,
                 threshold=0.5, min_speech_s=0.25, min_silence_s=0.6, preroll_s=0.3,
                 max_utterance_s=20.0, overlap_s=0.5, tail_s=0.2, sr=SAMPLE_RATE):
        self.vad, self.reset_fn = vad_fn, reset_fn
        self.thr, self.sr = threshold, sr
        self.fs = VAD_FRAME
        self.min_speech_f = max(1, int(min_speech_s * sr / self.fs))
        self.min_sil_f = max(1, int(min_silence_s * sr / self.fs))
        self.pre_f = int(preroll_s * sr / self.fs)
        self.max_f = int(max_utterance_s * sr / self.fs)
        self.ov_f = int(overlap_s * sr / self.fs)
        self.tail_f = int(tail_s * sr / self.fs)
        self._ring: Deque = deque(maxlen=self.pre_f + self.min_speech_f)
        self._rem = np.zeros(0, dtype=np.float32)
        self._rem_start = 0
        self._next_idx = 0
        self._frames: List = []          # (start_sample, frame) of the open utterance
        self._in = False
        self._run = 0
        self._sil = 0
        self._ids = 0
        self._cont = False
        self._ov = 0.0

    @property
    def in_speech(self) -> bool:
        return self._in

    def _mk(self, frames, forced=False) -> Utterance:
        self._ids += 1
        s = np.concatenate([f for _, f in frames])
        u = Utterance(self._ids, frames[0][0], s, forced, self._cont, self._ov, self.sr)
        return u

    def snapshot(self) -> Optional[Utterance]:
        """Audio of the utterance still in progress (for partial hypotheses)."""
        if not self._in or not self._frames:
            return None
        s = np.concatenate([f for _, f in self._frames])
        return Utterance(self._ids + 1, self._frames[0][0], s, False, self._cont, self._ov, self.sr)

    def _finish(self, forced=False) -> Utterance:
        frames = self._frames
        if not forced and self._sil > self.tail_f:          # trim trailing silence to a short tail
            frames = frames[:len(frames) - (self._sil - self.tail_f)]
        u = self._mk(frames, forced)
        if forced:
            keep = self._frames[-self.ov_f:] if self.ov_f else []
            self._frames = list(keep)
            self._cont, self._ov = True, (len(keep) * self.fs / self.sr)
        else:
            self._frames, self._in, self._cont, self._ov = [], False, False, 0.0
        self._sil = 0
        return u

    def feed(self, samples: np.ndarray, start_sample: int) -> List[Utterance]:
        out: List[Utterance] = []
        if len(self._rem) and start_sample != self._rem_start + len(self._rem):
            out += self._gap()
        elif not len(self._rem) and self._next_idx and start_sample != self._next_idx:
            out += self._gap()
        if not len(self._rem):
            self._rem_start = start_sample
        x = np.concatenate([self._rem, samples]) if len(self._rem) else np.asarray(samples, dtype=np.float32)
        pos = self._rem_start
        n = (len(x) // self.fs) * self.fs
        for i in range(0, n, self.fs):
            fr = x[i:i + self.fs]
            out += self._frame(pos + i, fr)
        self._rem = x[n:]
        self._rem_start = pos + n
        self._next_idx = self._rem_start + len(self._rem)
        return out

    def _gap(self) -> List[Utterance]:
        out = self.flush()
        self._rem = np.zeros(0, dtype=np.float32)
        self._ring.clear()
        self._run = 0
        if self.reset_fn:
            self.reset_fn()
        return out

    def _frame(self, idx: int, fr: np.ndarray) -> List[Utterance]:
        p = float(self.vad(fr))
        sp = p >= self.thr
        if not self._in:
            self._ring.append((idx, fr))
            self._run = self._run + 1 if sp else 0
            if self._run >= self.min_speech_f:
                take = list(self._ring)[-(self._run + self.pre_f):]
                self._frames, self._in, self._sil = take, True, 0
                self._cont, self._ov = False, 0.0
            return []
        self._frames.append((idx, fr))
        self._sil = 0 if sp else self._sil + 1
        if self._sil >= self.min_sil_f:
            u = self._finish()
            self._ring.clear()
            self._run = 0
            return [u]
        if len(self._frames) >= self.max_f:
            return [self._finish(forced=True)]
        return []

    def flush(self) -> List[Utterance]:
        if self._in and self._frames:
            u = self._finish()
            return [u]
        return []


_WORD = re.compile(r"[\w']+")


def _words(t: str) -> List[str]:
    return [w.lower() for w in _WORD.findall(t)]


def trim_overlap(prev_text: str, new_text: str, max_words: int = 8) -> str:
    """Drop words at the start of `new_text` that repeat the end of `prev_text`."""
    pw, raw = _words(prev_text), new_text.split()
    toks = [("".join(_WORD.findall(r))).lower() for r in raw]
    for k in range(min(max_words, len(pw), len(toks)), 0, -1):
        if pw[-k:] == toks[:k]:
            return " ".join(raw[k:])
    return new_text


class TranscriptAssembler:
    """Turn ASR results into transcript events, separating partial from final.

    * partial: provisional text for the open utterance; may be replaced; unchanged
      repeats are not re-emitted; never emitted after the segment is final.
    * final: immutable text for a closed utterance; text repeated from a forced
      split's overlap audio is trimmed.
    Timing granularity is "segment" (Whisper gives no word timestamps).
    """

    def __init__(self, keep_finals: int = 500):
        self.keep_finals = keep_finals
        self._final_ids = set()
        self._last_partial: Dict[int, str] = {}
        self._last_final_text = ""
        self._last_final_end = -1e9
        self._rev = 0
        self.finals: List[Dict[str, Any]] = []

    def _base(self, seg_id, start, end, text, status):
        self._rev += 1
        return {"event_type": "transcript", "status": status, "segment_id": seg_id,
                "revision": self._rev, "start": round(start, 3), "end": round(end, 3),
                "text": text, "timing_granularity": "segment",
                "speaker": None, "speaker_label": None, "speaker_status": "pending"}

    def partial(self, seg_id, start, end, text) -> Optional[Dict[str, Any]]:
        text = (text or "").strip()
        if seg_id in self._final_ids or not text or self._last_partial.get(seg_id) == text:
            return None
        self._last_partial[seg_id] = text
        return self._base(seg_id, start, end, text, "partial")

    def final(self, seg_id, start, end, text, continues_previous=False) -> Optional[Dict[str, Any]]:
        if seg_id in self._final_ids:
            return None
        text = (text or "").strip()
        if continues_previous and text and start - self._last_final_end < 1.0:
            text = trim_overlap(self._last_final_text, text).strip()
        self._final_ids.add(seg_id)
        self._last_partial.pop(seg_id, None)
        if not text:
            return None
        self._last_final_text, self._last_final_end = text, end
        ev = self._base(seg_id, start, end, text, "final")
        self.finals.append(ev)
        del self.finals[:-self.keep_finals]
        return ev
