"""
Turns raw module outputs into the versioned combined result (schema 1.0).

Pure functions only (no model calls, no audio I/O). This keeps them easy
to unit-test and lets Member 3 rebuild or re-read results without models.

Key rules
---------
* Every stage section has the same envelope fields: status, source,
  elapsed_seconds, error, notes. Stage-specific fields are always present
  and are `null` when the stage did not succeed (never 0 or "").
* Raw module output is kept; derived views (speaker association, YAMNet
  label summary / filtered patches) are added beside it and labelled.
* Whisper has no timestamps: `timing_available` is always false.
* Paths in the JSON are relative to the run folder; error messages are
  cleaned of absolute paths and anything that looks like a token.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import schemas as S

YAMNET_PATCH_SECONDS = 0.96     # values used inside yamnet_processor.py
YAMNET_HOP_SECONDS = 0.48

_PATH_KEYS = {"input_file", "output_file", "audio_file"}
_TOKEN_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{8,}"),                      # Hugging Face tokens
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}"),
    re.compile(r"(?i)((?:token|api[_-]?key|password)\s*[=:]\s*)\S+"),
)
MAX_ERROR_MESSAGE_CHARS = 600
# Any remaining absolute path (e.g. C:\Users\name\Desktop\x.wav or /home/name/x.wav)
# is shortened to <path>/<last part>. URLs (https://...) are left alone.
_WINDOWS_PATH = re.compile(r"(?<![\w/])[A-Za-z]:[\\/][^\s'\"<>|,;]*")
_POSIX_PATH = re.compile(r"(?<![\w:/.<>~\-])/(?:[^\s/'\"<>,;]+/)+[^\s/'\"<>,;]*")


# ---------------------------------------------------------------------------
# Sanitising
# ---------------------------------------------------------------------------
def _path_variants(p: Path) -> List[str]:
    s = str(p)
    return sorted({s, s.replace("\\", "/"), s.replace("/", "\\")}, key=len, reverse=True)


def sanitize_message(message: str, run_dir: Optional[Path] = None,
                     project_root: Optional[Path] = None) -> str:
    """Remove absolute paths, user names and secrets from an error message."""
    text = str(message)
    replacements: List[Tuple[str, str]] = []
    if run_dir is not None:
        replacements += [(v, "<run_dir>") for v in _path_variants(Path(run_dir))]
    if project_root is not None:
        replacements += [(v, "<project>") for v in _path_variants(Path(project_root))]
    try:
        replacements += [(v, "~") for v in _path_variants(Path.home())]
    except RuntimeError:
        pass
    for old, new in sorted(replacements, key=lambda kv: len(kv[0]), reverse=True):
        if len(old) > 3:
            text = text.replace(old, new)

    def _shorten(match: "re.Match[str]") -> str:
        parts = [p for p in re.split(r"[\\/]", match.group(0)) if p]
        return "<path>/" + (parts[-1] if parts else "")

    text = _WINDOWS_PATH.sub(_shorten, text)
    text = _POSIX_PATH.sub(_shorten, text)
    for pattern in _TOKEN_PATTERNS:
        text = pattern.sub(lambda m: (m.group(1) if m.groups() else "") + "***", text)
    if len(text) > MAX_ERROR_MESSAGE_CHARS:
        text = text[:MAX_ERROR_MESSAGE_CHARS] + " ...(truncated; see pipeline.log)"
    return text


def public_path(value: Any, run_dir: Path, project_root: Path,
                input_path: Optional[Path] = None) -> Any:
    """Convert an absolute path into the relative form used in the JSON."""
    if not isinstance(value, (str, Path)) or not str(value):
        return value
    p = Path(value)
    try:
        p = p.resolve()
    except OSError:
        return Path(str(value)).name
    if input_path is not None and p == Path(input_path).resolve():
        return p.name
    for base in (Path(run_dir).resolve(), Path(project_root).resolve()):
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            continue
    return p.name


def sanitize_paths(obj: Any, run_dir: Path, project_root: Path,
                   input_path: Optional[Path] = None) -> Any:
    """Recursively make path-valued fields (input_file, output_file, audio_file) relative."""
    if isinstance(obj, dict):
        return {k: (public_path(v, run_dir, project_root, input_path) if k in _PATH_KEYS
                    else sanitize_paths(v, run_dir, project_root, input_path))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_paths(v, run_dir, project_root, input_path) for v in obj]
    return obj


# ---------------------------------------------------------------------------
# Interval helpers
# ---------------------------------------------------------------------------
def merge_intervals(intervals: Iterable[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Union of intervals, sorted. Zero/negative-length intervals are dropped."""
    merged: List[List[float]] = []
    for start, end in sorted((float(s), float(e)) for s, e in intervals if float(e) > float(s)):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(s, e) for s, e in merged]


def overlap_seconds(start: float, end: float, intervals: Sequence[Tuple[float, float]]) -> float:
    return sum(max(0.0, min(end, e) - max(start, s)) for s, e in intervals)


def speaker_intervals(diar_segments: Sequence[Dict[str, Any]]) -> Dict[str, List[Tuple[float, float]]]:
    by_speaker: Dict[str, List[Tuple[float, float]]] = {}
    for seg in diar_segments:
        by_speaker.setdefault(str(seg["speaker"]), []).append((float(seg["start"]), float(seg["end"])))
    return {spk: merge_intervals(iv) for spk, iv in by_speaker.items()}


def overlapping_speech_regions(diar_segments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Time regions where pyannote reports two or more speakers at once."""
    events: List[Tuple[float, int, str]] = []
    for spk, ivs in speaker_intervals(diar_segments).items():
        for s, e in ivs:
            events += [(s, 1, spk), (e, -1, spk)]
    events.sort(key=lambda ev: (ev[0], ev[1]))      # ends (-1) before starts (+1) at equal times
    active: Dict[str, int] = {}
    regions: List[Dict[str, Any]] = []
    prev_t: Optional[float] = None
    for t, kind, spk in events:
        speakers_now = sorted(k for k, v in active.items() if v > 0)
        if prev_t is not None and t > prev_t and len(speakers_now) >= 2:
            if regions and abs(regions[-1]["end"] - prev_t) < 1e-9 and regions[-1]["speakers"] == speakers_now:
                regions[-1]["end"] = t
            else:
                regions.append({"start": prev_t, "end": t, "speakers": speakers_now})
        active[spk] = active.get(spk, 0) + kind
        prev_t = t
    for r in regions:
        r["start"], r["end"] = round(r["start"], 3), round(r["end"], 3)
        r["duration"] = round(r["end"] - r["start"], 3)
    return regions


def associate_speakers(vad_segments: Sequence[Dict[str, Any]],
                       diar_segments: Sequence[Dict[str, Any]],
                       min_overlap_ratio: float = 0.10) -> List[Dict[str, Any]]:
    """
    APPROXIMATE speaker association per VAD speech segment.

    For each speaker, that speaker's diarization turns are merged into a
    union of intervals. overlap = |VAD segment ∩ speaker intervals| in
    seconds; ratio = overlap / VAD segment duration. Every speaker with
    overlap > 0 is listed (largest first). `primary_speaker` is the one with
    the largest overlap (None if no speaker overlaps: "unassigned").
    `multiple_speakers` is True if at least two speakers each cover
    >= min_overlap_ratio of the segment.

    This is segment-level and approximate. It says nothing about which
    words were spoken by whom (Whisper has no word timestamps).
    """
    spk_iv = speaker_intervals(diar_segments)
    out: List[Dict[str, Any]] = []
    for seg in vad_segments:
        start, end = float(seg["start"]), float(seg["end"])
        dur = max(end - start, 0.0)
        speakers = []
        for spk, ivs in spk_iv.items():
            ov = overlap_seconds(start, end, ivs)
            if ov > 0:
                speakers.append({"speaker": spk, "overlap_seconds": round(ov, 3),
                                 "overlap_ratio": round(ov / dur, 3) if dur > 0 else 0.0})
        speakers.sort(key=lambda d: (-d["overlap_seconds"], d["speaker"]))
        significant = [s for s in speakers if s["overlap_ratio"] >= min_overlap_ratio]
        out.append({
            "segment_id": seg.get("segment_id"),
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(dur, 3),
            "speakers": speakers,
            "primary_speaker": speakers[0]["speaker"] if speakers else None,
            "assignment": "assigned" if speakers else "unassigned",
            "multiple_speakers": len(significant) >= 2,
        })
    return out


# ---------------------------------------------------------------------------
# YAMNet derived views (raw output is never altered)
# ---------------------------------------------------------------------------
def yamnet_label_summary(segments: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per label: max confidence, first time seen, number of patches where it was in the top-k."""
    stats: Dict[str, Dict[str, Any]] = {}
    for seg in segments:
        for pred in seg.get("predictions", []):
            label, conf = str(pred["sound"]), float(pred["confidence"])
            st = stats.setdefault(label, {"sound": label, "max_confidence": conf,
                                          "first_seen_seconds": float(seg["start_seconds"]),
                                          "patches_in_top_k": 0})
            st["patches_in_top_k"] += 1
            if conf > st["max_confidence"]:
                st["max_confidence"] = conf
    ranked = sorted(stats.values(), key=lambda d: (-d["max_confidence"], d["sound"]))
    for r in ranked:
        r["max_confidence"] = round(r["max_confidence"], 4)
    return ranked


def yamnet_filtered_segments(segments: Sequence[Dict[str, Any]], threshold: float) -> List[Dict[str, Any]]:
    """Patches whose top-k predictions reach `threshold` (only those predictions kept)."""
    kept = []
    for seg in segments:
        preds = [p for p in seg.get("predictions", []) if float(p["confidence"]) >= threshold]
        if preds:
            kept.append({"start_seconds": seg["start_seconds"], "end_seconds": seg["end_seconds"],
                         "predictions": preds})
    return kept


# ---------------------------------------------------------------------------
# Stage sections
# ---------------------------------------------------------------------------
def _envelope(sr: S.StageResult) -> Dict[str, Any]:
    return {"status": sr.status, "source": sr.source,
            "elapsed_seconds": None if sr.elapsed_seconds is None else round(sr.elapsed_seconds, 3),
            "error": sr.error, "notes": list(sr.notes)}


def format_noise_reduction(sr: S.StageResult) -> Dict[str, Any]:
    d, ok = sr.data, sr.ok
    return {**_envelope(sr),
            "output_file": d.get("output_file") if ok else None,
            "original_duration_seconds": d.get("original_duration") if ok else None,
            "enhanced_duration_seconds": d.get("enhanced_duration") if ok else None,
            "original_sample_rate": d.get("original_sample_rate") if ok else None,
            "enhanced_sample_rate": d.get("enhanced_sample_rate") if ok else None,
            "model_sample_rate": d.get("model_sample_rate") if ok else None}


def format_vad(sr: S.StageResult) -> Dict[str, Any]:
    d, ok = sr.data, sr.ok
    segs = list(d.get("speech_segments", [])) if ok else None
    return {**_envelope(sr),
            "sample_rate": d.get("sample_rate") if ok else None,
            "total_duration_seconds": d.get("total_duration") if ok else None,
            "speech_segment_count": len(segs) if ok else None,
            "speech_seconds": round(sum(float(s["duration"]) for s in segs), 3) if ok else None,
            "segments": segs}


def format_transcription(sr: S.StageResult) -> Dict[str, Any]:
    d, ok = sr.data, sr.ok
    return {**_envelope(sr),
            "text": d.get("text") if ok else None,
            "language": "en",
            "timing_available": False,          # Whisper loader returns no timestamps
            "timing_granularity": "none",
            "audio_seconds": d.get("audio_seconds") if ok else None,
            "inference_seconds": d.get("inference_seconds") if ok else None,
            "num_windows": d.get("num_windows") if ok else None,
            "silent": d.get("silent") if ok else None,
            "real_time_factor": d.get("real_time_factor") if ok else None,
            "device": d.get("device") if ok else None}


def format_diarization(sr: S.StageResult, requested_source: str) -> Dict[str, Any]:
    ok = sr.ok
    segs = list(sr.data.get("segments", [])) if ok else None
    speakers = sorted({str(s["speaker"]) for s in segs}) if ok else None
    return {**_envelope(sr),
            "requested_source": requested_source,
            "speaker_count": len(speakers) if ok else None,
            "speakers": speakers,
            "segment_count": len(segs) if ok else None,
            "segments": segs,
            "overlapping_speech_regions": overlapping_speech_regions(segs) if ok else None}


def format_environmental(sr: S.StageResult, top_k: int, threshold: Optional[float]) -> Dict[str, Any]:
    d, ok = sr.data, sr.ok
    segs = list(d.get("segments", [])) if ok else None
    filt = None
    if ok and threshold is not None:
        fs = yamnet_filtered_segments(segs, float(threshold))
        filt = {"threshold": float(threshold), "segment_count": len(fs), "segments": fs}
    return {**_envelope(sr),
            "experimental": True,
            "model": d.get("model") if ok else None,
            "total_sound_classes": d.get("total_sound_classes") if ok else None,
            "sample_rate": d.get("sample_rate") if ok else None,
            "duration_seconds": d.get("duration_seconds") if ok else None,
            "patch_seconds": YAMNET_PATCH_SECONDS,
            "hop_seconds": YAMNET_HOP_SECONDS,
            "top_k": int(top_k),
            "segment_count": len(segs) if ok else None,
            "segments": segs,
            "label_summary": yamnet_label_summary(segs) if ok else None,
            "filtered": filt}


# ---------------------------------------------------------------------------
# Status, summary, combined result
# ---------------------------------------------------------------------------
def overall_status(stage_results: Dict[str, S.StageResult], input_valid: bool) -> str:
    """
    success          every enabled stage succeeded
    failed           input invalid, or every enabled stage failed
    partial_success  anything in between (incl. noise-reduction fallback)
    Skipped (disabled) stages do not count either way.
    """
    if not input_valid:
        return S.STATUS_FAILED
    enabled = [r for r in stage_results.values() if r.status != S.STAGE_SKIPPED]
    if not enabled:
        return S.STATUS_FAILED
    failed = [r for r in enabled if r.status == S.STAGE_FAILED]
    if not failed:
        return S.STATUS_SUCCESS
    if len(failed) == len(enabled):
        return S.STATUS_FAILED
    return S.STATUS_PARTIAL


def build_summary(processing: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    tr, vad = processing[S.TRANSCRIPTION], processing[S.VAD]
    di, env = processing[S.DIARIZATION], processing[S.ENVIRONMENTAL]
    top = None
    if env["status"] == S.STAGE_SUCCESS:
        top = [{"sound": x["sound"], "max_confidence": x["max_confidence"]}
               for x in env["label_summary"][:5]]
    return {
        "transcript_available": tr["status"] == S.STAGE_SUCCESS and bool((tr["text"] or "").strip()),
        "speaker_count": di["speaker_count"],
        "speech_segment_count": vad["speech_segment_count"],
        "environmental_segment_count": env["segment_count"],
        "top_environmental_sounds": top,
        "stage_statuses": {s: processing[s]["status"] for s in S.STAGES},
    }


def build_association(processing: Dict[str, Dict[str, Any]], min_ratio: float) -> Dict[str, Any]:
    vad, di = processing[S.VAD], processing[S.DIARIZATION]
    base = {
        "approximate": True,
        "method": ("For each VAD speech segment, the overlap in seconds with each pyannote "
                   "speaker's merged turns; ratio = overlap / segment duration. Segment-level "
                   "only: it does not indicate which words were spoken by which speaker."),
        "min_overlap_ratio_for_multiple_speakers": float(min_ratio),
    }
    if vad["status"] == S.STAGE_SUCCESS and di["status"] == S.STAGE_SUCCESS:
        return {**base, "status": S.STAGE_SUCCESS, "reason": None,
                "segments": associate_speakers(vad["segments"], di["segments"], min_ratio)}
    missing = [n for n, sec in ((S.VAD, vad), (S.DIARIZATION, di)) if sec["status"] != S.STAGE_SUCCESS]
    return {**base, "status": S.STAGE_SKIPPED,
            "reason": f"requires successful {' and '.join(missing)}", "segments": None}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def build_combined_result(*, run_id: str, created_at: str, config: S.PipelineConfig,
                          input_meta: Optional[Dict[str, Any]], input_valid: bool,
                          stage_results: Dict[str, S.StageResult],
                          audio_sources: Dict[str, Any], errors: List[Dict[str, Any]],
                          warnings: List[str], timing: Dict[str, Any]) -> Dict[str, Any]:
    processing = {
        S.NOISE_REDUCTION: format_noise_reduction(stage_results[S.NOISE_REDUCTION]),
        S.VAD: format_vad(stage_results[S.VAD]),
        S.TRANSCRIPTION: format_transcription(stage_results[S.TRANSCRIPTION]),
        S.DIARIZATION: format_diarization(stage_results[S.DIARIZATION], config.diarization_source),
        S.ENVIRONMENTAL: format_environmental(stage_results[S.ENVIRONMENTAL],
                                              config.yamnet_top_k, config.yamnet_threshold),
    }
    return {
        "schema_version": S.SCHEMA_VERSION,
        "pipeline_version": S.PIPELINE_VERSION,
        "run_id": run_id,
        "created_at": created_at,
        "status": overall_status(stage_results, input_valid),
        "input": input_meta or {},
        "config": config.to_public_dict(),
        "audio_sources": audio_sources,
        "processing": processing,
        "speech_segments_with_speakers": build_association(processing, config.association_min_overlap_ratio),
        "errors": errors,
        "warnings": warnings,
        "summary": build_summary(processing),
        "timing": timing,
    }


def write_json(path: Path, data: Any) -> None:
    """Write JSON atomically (temp file + rename), UTF-8, readable indentation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
