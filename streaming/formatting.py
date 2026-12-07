"""Human-readable terminal lines for live events (ASCII only, Windows-console safe)."""
from __future__ import annotations

from typing import Any, Dict, Optional


def speaker_text(ev: Dict[str, Any]) -> str:
    status = ev.get("speaker_status")
    if status == "assigned":
        return ev.get("speaker_label") or ev.get("speaker") or "speaker"
    return {"overlap": "overlapping speakers", "pending": "speaker pending",
            "unknown": "speaker unknown"}.get(status or "", "speaker pending")


def format_event_line(ev: Dict[str, Any]) -> Optional[str]:
    """One printable line for an event, or None for events not shown in the terminal."""
    t = ev.get("event_type")
    if t == "transcript":
        who = f" ({speaker_text(ev)})" if ev["status"] == "final" else ""
        return f"[{ev['start']:7.2f}-{ev['end']:7.2f}] {ev['status'].upper():7}{who} {ev['text']}"
    if t == "speaker_assignment":
        snippet = (ev.get("text") or "")[:50]
        return (f"[{ev['start']:7.2f}-{ev['end']:7.2f}] SPEAKER  segment {ev['segment_id']} -> "
                f"{speaker_text(ev)}  \"{snippet}\"")
    if t == "environment" and ev.get("phase") == "started":
        return (f"[{ev['start']:7.2f}] SOUND   {ev['label']} ({ev['category']}, "
                f"{ev['peak_confidence']:.2f}) - model prediction")
    if t == "error":
        return f"! {ev['stage']}: {ev['error_type']}: {ev['message']}"
    if t == "gap":
        return f"! audio gap {ev['start']}-{ev['end']} in {ev['stage']} ({ev['reason']})"
    return None
