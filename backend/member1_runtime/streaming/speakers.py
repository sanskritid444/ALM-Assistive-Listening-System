"""Speaker timeline with stable session labels and conservative transcript alignment.

Speaker labels are anonymous voice clusters, not identities. A transcript segment
gets a speaker only when the diarization turns overlap it strongly. Statuses:

* "assigned" - one speaker covers >= assign_min of the segment
* "overlap"  - two or more speakers each cover >= overlap_min (speaker is None)
* "pending"  - diarization has not yet covered this part of the timeline; a later
               `speaker_assignment` event will resolve it
* "unknown"  - diarization covered the time but gave insufficient evidence
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple


def _ov(a0, a1, b0, b1) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def display_label(session_label: str) -> str:
    """SPEAKER_00 -> "Speaker 1" (for people-facing output; ids stay SPEAKER_nn)."""
    try:
        return f"Speaker {int(session_label.rsplit('_', 1)[1]) + 1}"
    except (IndexError, ValueError):
        return session_label


class SpeakerTimeline:
    def __init__(self, match_min_overlap_s=0.5, assign_min=0.6, overlap_min=0.2):
        self.turns: List[Dict[str, Any]] = []      # session-time turns with session labels
        self.covered: List[Tuple[float, float]] = []   # time ranges diarization has examined
        self._n = 0
        self.match_min, self.assign_min, self.overlap_min = match_min_overlap_s, assign_min, overlap_min

    def _new_label(self) -> str:
        l = f"SPEAKER_{self._n:02d}"
        self._n += 1
        return l

    # ------------------------------------------------------------ coverage
    def mark_covered(self, start: float, end: float) -> None:
        """Record that diarization examined [start, end] (even if it found no speech)."""
        spans = sorted(self.covered + [(start, end)])
        merged: List[Tuple[float, float]] = []
        for s, e in spans:
            if merged and s <= merged[-1][1] + 1e-6:
                merged[-1] = (merged[-1][0], max(merged[-1][1], e))
            else:
                merged.append((s, e))
        self.covered = merged

    def covered_fraction(self, start: float, end: float) -> float:
        dur = max(end - start, 1e-6)
        return min(1.0, sum(_ov(start, end, s, e) for s, e in self.covered) / dur)

    # -------------------------------------------------------------- update
    def update(self, window_start_s: float, local_turns: List[Dict[str, Any]],
               window_end_s: float = None) -> List[Dict[str, Any]]:
        """Merge one diarization window.

        Local labels are valid only inside their window; they are mapped to session
        labels by overlap with the existing timeline, and unmatched clusters get a new
        label. Existing turns that cross the window start are trimmed, not dropped;
        turns inside the window are replaced by the new (better-informed) result.
        """
        w0 = window_start_s
        shifted = [{**t, "start": t["start"] + w0, "end": t["end"] + w0} for t in local_turns]
        w1 = window_end_s if window_end_s is not None else max([t["end"] for t in shifted] + [w0])
        mapping: Dict[str, str] = {}
        if shifted:
            locals_ = sorted({t["speaker"] for t in shifted})
            score: Dict[Tuple[str, str], float] = {}
            for t in shifted:
                for e in self.turns:
                    o = _ov(t["start"], t["end"], e["start"], e["end"])
                    if o > 0:
                        k = (t["speaker"], e["speaker"])
                        score[k] = score.get(k, 0.0) + o
            used = set()
            for (loc, ses), s in sorted(score.items(), key=lambda kv: -kv[1]):
                if s >= self.match_min and loc not in mapping and ses not in used:
                    mapping[loc] = ses
                    used.add(ses)
            for loc in locals_:
                if loc not in mapping:
                    mapping[loc] = self._new_label()
        kept: List[Dict[str, Any]] = []
        for e in self.turns:
            if e["end"] <= w0:
                kept.append(e)
            elif e["start"] < w0:                           # crosses the window start: keep the earlier part
                kept.append({**e, "end": round(w0, 3)})
        new = [{"speaker": mapping[t["speaker"]], "start": round(t["start"], 3), "end": round(t["end"], 3)}
               for t in shifted]
        self.turns = sorted(kept + new, key=lambda e: e["start"])
        self.mark_covered(w0, w1)
        return new

    # --------------------------------------------------------------- align
    def align(self, start: float, end: float) -> Dict[str, Any]:
        dur = max(end - start, 1e-6)
        per: Dict[str, float] = {}
        for t in self.turns:
            o = _ov(start, end, t["start"], t["end"])
            if o > 0:
                per[t["speaker"]] = per.get(t["speaker"], 0.0) + o
        cov = {k: round(v / dur, 3) for k, v in per.items()}
        ranked = sorted(cov.items(), key=lambda kv: -kv[1])
        strong = [k for k, v in ranked if v >= self.overlap_min]
        if len(strong) >= 2:
            return {"speaker": None, "speaker_label": None, "speaker_status": "overlap", "speaker_coverage": cov}
        if ranked and ranked[0][1] >= self.assign_min:
            return {"speaker": ranked[0][0], "speaker_label": display_label(ranked[0][0]),
                    "speaker_status": "assigned", "speaker_coverage": cov}
        status = "unknown" if self.covered_fraction(start, end) >= 0.999 else "pending"
        return {"speaker": None, "speaker_label": None, "speaker_status": status, "speaker_coverage": cov}
