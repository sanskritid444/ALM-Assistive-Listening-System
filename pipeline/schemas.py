"""
Data structures and the versioned output contract of the ALM audio pipeline.

Everything that Member 3 (backend / orchestration) relies on is defined here:
stage names, status values, the configuration object, the per-stage result
envelope and a dependency-free validator for `combined_result.json`.

The full field-by-field description is in docs/API_CONTRACT.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .exceptions import PipelineConfigError

SCHEMA_VERSION = "1.0"
PIPELINE_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Status values
# ---------------------------------------------------------------------------
STATUS_SUCCESS = "success"
STATUS_PARTIAL = "partial_success"
STATUS_FAILED = "failed"
OVERALL_STATUSES = (STATUS_SUCCESS, STATUS_PARTIAL, STATUS_FAILED)

STAGE_SUCCESS = "success"
STAGE_FAILED = "failed"
STAGE_SKIPPED = "skipped"          # disabled by configuration (never an error)
STAGE_STATUSES = (STAGE_SUCCESS, STAGE_FAILED, STAGE_SKIPPED)

# ---------------------------------------------------------------------------
# Stage names (also the module_outputs/<name>.json file names)
# ---------------------------------------------------------------------------
NOISE_REDUCTION = "noise_reduction"
VAD = "vad"
TRANSCRIPTION = "transcription"
DIARIZATION = "diarization"
ENVIRONMENTAL = "environmental_sounds"

STAGES = (NOISE_REDUCTION, VAD, TRANSCRIPTION, DIARIZATION, ENVIRONMENTAL)
MODULE_OUTPUT_FILES = {
    NOISE_REDUCTION: "noise_reduction.json",
    VAD: "vad.json",
    TRANSCRIPTION: "transcription.json",
    DIARIZATION: "diarization.json",
    ENVIRONMENTAL: "yamnet.json",
}

# Audio sources a stage can read
SOURCE_ORIGINAL = "original"
SOURCE_ENHANCED = "enhanced"
AUDIO_SOURCES = (SOURCE_ORIGINAL, SOURCE_ENHANCED)

# File types every stage can read. VAD and YAMNet read audio with soundfile
# (libsndfile), so formats such as .m4a are deliberately not accepted.
SUPPORTED_EXTENSIONS = (".wav", ".flac", ".ogg", ".mp3")

# Run-folder layout (paths inside the JSON are relative to the run folder)
ENHANCED_DIR = "enhanced"
ENHANCED_FILE_NAME = "enhanced_audio.wav"
MODULE_OUTPUTS_DIR = "module_outputs"
COMBINED_FILE_NAME = "combined_result.json"
LOG_FILE_NAME = "pipeline.log"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class PipelineConfig:
    """
    Settings for one AudioPipeline instance.

    Every stage is enabled by default. Disabled stages are reported as
    "skipped". Thresholds of the underlying models (VAD, pyannote) are NOT
    configured here: the existing, evaluated module settings are used.
    """

    enable_noise_reduction: bool = True
    enable_vad: bool = True
    enable_transcription: bool = True
    enable_diarization: bool = True
    enable_yamnet: bool = True

    # Which audio pyannote receives. "enhanced" follows the project
    # architecture; note that the existing DER evaluation was done on
    # original audio (see docs/KNOWN_LIMITATIONS.md).
    diarization_source: str = SOURCE_ENHANCED

    # If noise reduction fails, run VAD / Whisper / pyannote on the original
    # recording instead (recorded as a fallback, status partial_success).
    speech_fallback_to_original: bool = True

    # YAMNet: number of top classes kept per 0.96 s patch (raw output).
    yamnet_top_k: int = 10
    # Optional extra, *filtered* view of YAMNet patches. None = no filtering.
    # The raw patches are always kept.
    yamnet_threshold: Optional[float] = None

    # Approximate speaker association: a speaker counts towards
    # "multiple_speakers" if it covers at least this fraction of a VAD
    # segment. All raw overlaps are reported regardless.
    association_min_overlap_ratio: float = 0.10

    # Where run folders are created. None = <project>/results/pipeline
    output_dir: Optional[Path] = None

    # VADProcessor() calls torch.set_num_threads(1) for the whole process,
    # which would also slow Whisper / pyannote / DeepFilterNet. When True,
    # VAD loads and runs with 1 thread (as tested) and the previous thread
    # count is restored after each VAD call.
    restore_torch_threads_after_vad: bool = True

    def validate(self) -> None:
        if self.diarization_source not in AUDIO_SOURCES:
            raise PipelineConfigError(
                f"diarization_source must be one of {AUDIO_SOURCES}, "
                f"got {self.diarization_source!r}"
            )
        if not any(self.enabled_stages().values()):
            raise PipelineConfigError("At least one processing stage must be enabled.")
        if int(self.yamnet_top_k) < 1:
            raise PipelineConfigError("yamnet_top_k must be at least 1.")
        if self.yamnet_threshold is not None and not 0.0 <= float(self.yamnet_threshold) <= 1.0:
            raise PipelineConfigError("yamnet_threshold must be between 0 and 1 (or None).")
        if not 0.0 <= float(self.association_min_overlap_ratio) <= 1.0:
            raise PipelineConfigError("association_min_overlap_ratio must be between 0 and 1.")

    def enabled_stages(self) -> Dict[str, bool]:
        return {
            NOISE_REDUCTION: bool(self.enable_noise_reduction),
            VAD: bool(self.enable_vad),
            TRANSCRIPTION: bool(self.enable_transcription),
            DIARIZATION: bool(self.enable_diarization),
            ENVIRONMENTAL: bool(self.enable_yamnet),
        }

    def to_public_dict(self) -> Dict[str, Any]:
        """Configuration as written into combined_result.json (no paths)."""
        return {
            "stages_enabled": self.enabled_stages(),
            "diarization_source": self.diarization_source,
            "speech_fallback_to_original": self.speech_fallback_to_original,
            "yamnet_top_k": int(self.yamnet_top_k),
            "yamnet_threshold": None if self.yamnet_threshold is None else float(self.yamnet_threshold),
            "association_min_overlap_ratio": float(self.association_min_overlap_ratio),
        }


# ---------------------------------------------------------------------------
# Per-stage result envelope
# ---------------------------------------------------------------------------
@dataclass
class StageResult:
    """Uniform wrapper around one module's output."""

    stage: str
    status: str                          # success | failed | skipped
    source: Optional[str] = None         # original | enhanced | None (skipped)
    elapsed_seconds: Optional[float] = None
    data: Dict[str, Any] = field(default_factory=dict)   # module output (raw, path-sanitised)
    error: Optional[Dict[str, Any]] = None                # {error_type, message}
    notes: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == STAGE_SUCCESS

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Result returned by AudioPipeline.run()
# ---------------------------------------------------------------------------
@dataclass
class PipelineResult:
    """What `AudioPipeline.run()` returns."""

    status: str                         # success | partial_success | failed
    run_id: str
    run_dir: Path                       # absolute folder of this run
    combined_json_path: Path            # absolute path of combined_result.json
    enhanced_audio_path: Optional[Path] # absolute path, None if not produced
    data: Dict[str, Any]                # the combined result (same as the JSON file)

    @property
    def ok(self) -> bool:
        return self.status == STATUS_SUCCESS

    @property
    def errors(self) -> List[Dict[str, Any]]:
        return list(self.data.get("errors", []))

    def to_dict(self) -> Dict[str, Any]:
        return self.data


# ---------------------------------------------------------------------------
# Validator for combined_result.json (no external dependency)
# ---------------------------------------------------------------------------
_REQUIRED_TOP_LEVEL = {
    "schema_version": str, "pipeline_version": str, "run_id": str, "created_at": str,
    "status": str, "input": dict, "config": dict, "audio_sources": dict,
    "processing": dict, "speech_segments_with_speakers": dict,
    "errors": list, "warnings": list, "summary": dict, "timing": dict,
}
_REQUIRED_SUMMARY = ("transcript_available", "speaker_count", "speech_segment_count",
                     "environmental_segment_count", "top_environmental_sounds",
                     "stage_statuses")


def validate_combined_result(result: Dict[str, Any]) -> List[str]:
    """
    Check a combined result against the v1.0 contract.

    Returns a list of problems (empty list = valid). Used by the tests and
    useful for Member 3 when upgrading between schema versions.
    """
    problems: List[str] = []
    for key, typ in _REQUIRED_TOP_LEVEL.items():
        if key not in result:
            problems.append(f"missing top-level field '{key}'")
        elif not isinstance(result[key], typ):
            problems.append(f"'{key}' should be {typ.__name__}")
    if problems:
        return problems

    if result["schema_version"] != SCHEMA_VERSION:
        problems.append(f"schema_version {result['schema_version']!r} != {SCHEMA_VERSION!r}")
    if result["status"] not in OVERALL_STATUSES:
        problems.append(f"invalid overall status {result['status']!r}")

    for stage in STAGES:
        section = result["processing"].get(stage)
        if not isinstance(section, dict):
            problems.append(f"processing.{stage} missing")
            continue
        if section.get("status") not in STAGE_STATUSES:
            problems.append(f"processing.{stage}.status invalid: {section.get('status')!r}")
        if section.get("status") == STAGE_FAILED and not section.get("error"):
            problems.append(f"processing.{stage} failed without an error description")

    env = result["processing"].get(ENVIRONMENTAL, {})
    if env.get("status") == STAGE_SUCCESS:
        if env.get("source") != SOURCE_ORIGINAL:
            problems.append("environmental_sounds must use the original audio")
        if env.get("experimental") is not True:
            problems.append("environmental_sounds must be flagged experimental")

    tr = result["processing"].get(TRANSCRIPTION, {})
    if tr.get("status") == STAGE_SUCCESS and tr.get("timing_available") is not False:
        problems.append("transcription.timing_available must be false (no timestamps exist)")

    assoc = result["speech_segments_with_speakers"]
    if assoc.get("approximate") is not True:
        problems.append("speech_segments_with_speakers must be flagged approximate")

    for key in _REQUIRED_SUMMARY:
        if key not in result["summary"]:
            problems.append(f"summary.{key} missing")

    stage_statuses = [result["processing"].get(s, {}).get("status") for s in STAGES]
    if result["status"] == STATUS_SUCCESS and STAGE_FAILED in stage_statuses:
        problems.append("overall status is success although a stage failed")
    for e in result["errors"]:
        if not {"stage", "error_type", "message"} <= set(e):
            problems.append(f"error entry missing fields: {e}")
    return problems
