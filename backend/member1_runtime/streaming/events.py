"""Temporal aggregation of per-frame YAMNet predictions into environmental events.

A YAMNet frame prediction is a *model output*, not a confirmed real-world event.
Events produced here are therefore always labelled `source="model_prediction"`,
`confirmed=False`.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

# Substring match (lower case) against YAMNet display names.
SAFETY_KEYWORDS = (
    "alarm", "siren", "smoke detector", "horn", "honk", "knock", "doorbell", "bell",
    "buzzer", "beep", "glass", "shatter", "scream", "baby cry", "crying", "gunshot",
    "explosion", "emergency vehicle", "fire engine", "ambulance", "police car", "bang",
)
SPEECH_KEYWORDS = ("speech", "conversation", "narration", "male speech", "female speech",
                   "child speech", "babbling", "singing", "synthetic singing", "whispering")


IGNORED_LABELS = ("silence",)      # YAMNet's "no sound" class is not an event


def categorize(label: str) -> str:
    l = label.lower()
    if l in IGNORED_LABELS:
        return "ignored"
    if any(k in l for k in SAFETY_KEYWORDS):
        return "safety"
    if any(k in l for k in SPEECH_KEYWORDS):
        return "speech"
    return "general"


@dataclass
class _Open:
    label: str
    category: str
    start: float
    end: float
    peak: float
    total: float = 0.0
    frames: int = 0
    announced: bool = False
    event_id: int = 0


class EnvironmentalEventAggregator:
    """Merge overlapping frame predictions into start/end events.

    * a frame supports a label if its confidence >= threshold (lower for safety labels);
    * frames of the same label closer than `merge_gap_s` belong to one event (cooldown);
    * general sounds need `min_frames` frames; safety sounds are reported from 1 frame,
      so short alarms / horns / knocks are not filtered out for being brief;
    * a "started" event is emitted once (no repeated notifications for a continuing
      sound), and an "ended" event with peak/mean confidence when it stops.
    """

    def __init__(self, threshold=0.35, safety_threshold=0.15, min_frames=2,
                 merge_gap_s=1.0, report_speech=False):
        self.threshold, self.safety_threshold = threshold, safety_threshold
        self.min_frames, self.merge_gap_s, self.report_speech = min_frames, merge_gap_s, report_speech
        self._open: Dict[str, _Open] = {}
        self._ids = itertools.count(1)
        self.suppressed = 0
        self.frames_seen = 0

    def _event(self, o: _Open, phase: str) -> Dict[str, Any]:
        return {
            "event_type": "environment", "phase": phase, "event_id": o.event_id,
            "label": o.label, "category": o.category,
            "start": round(o.start, 3), "end": round(o.end, 3),
            "peak_confidence": round(o.peak, 4),
            "mean_confidence": round(o.total / max(o.frames, 1), 4),
            "frames": o.frames, "source": "model_prediction", "confirmed": False,
        }

    def update(self, frames: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """frames: dicts with start, end, predictions=[{sound, confidence}] in time order."""
        out: List[Dict[str, Any]] = []
        for fr in frames:
            self.frames_seen += 1
            start, end = float(fr["start"]), float(fr["end"])
            seen = set()
            for p in fr["predictions"]:
                label, conf = p["sound"], float(p["confidence"])
                cat = categorize(label)
                if cat == "ignored" or (cat == "speech" and not self.report_speech):
                    continue
                if conf < (self.safety_threshold if cat == "safety" else self.threshold):
                    continue
                seen.add(label)
                o = self._open.get(label)
                if o is not None and start - o.end > self.merge_gap_s:
                    out.extend(self._close(label))
                    o = None
                if o is None:
                    o = self._open[label] = _Open(label, cat, start, end, conf)
                o.end, o.peak = max(o.end, end), max(o.peak, conf)
                o.total += conf
                o.frames += 1
                need = 1 if cat == "safety" else self.min_frames
                if not o.announced and o.frames >= need:
                    o.announced, o.event_id = True, next(self._ids)
                    out.append(self._event(o, "started"))
            for label in [l for l, o in self._open.items() if l not in seen
                          and start - o.end > self.merge_gap_s]:
                out.extend(self._close(label))
        return out

    def _close(self, label: str) -> List[Dict[str, Any]]:
        o = self._open.pop(label)
        if not o.announced:
            self.suppressed += 1                      # counted, not hidden
            return []
        return [self._event(o, "ended")]

    def flush(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for label in list(self._open):
            out.extend(self._close(label))
        return out
