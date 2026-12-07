"""Configuration for the live pipeline (kept separate from the implementation).

All durations are seconds. Defaults are *starting points* chosen from the batch
timings in the master prompt (Whisper ~3.9x, pyannote ~3.4x real time on the
6 GB Ryzen 5 5500U) and have NOT yet been benchmarked in live mode.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict

SAMPLE_RATE = 16_000        # every model branch works on mono float32 16 kHz
VAD_FRAME = 512             # Silero VAD frame at 16 kHz (32 ms)
YAMNET_PATCH_S = 0.96
YAMNET_HOP_S = 0.48


@dataclass
class LiveConfig:
    mode: str = "balanced"
    # --- capture / queues (all bounded) ---
    raw_queue_blocks: int = 200            # ~20 s of 0.1 s blocks
    speech_queue_blocks: int = 400
    env_queue_chunks: int = 8
    asr_queue_items: int = 4
    output_queue_events: int = 1000
    # --- YAMNet branch ---
    enable_yamnet: bool = True
    env_chunk_s: float = 2.4               # 4 YAMNet frames; hop below keeps the 0.48 s grid gap-free
    env_hop_s: float = 1.92
    yamnet_threshold: float = 0.35
    yamnet_safety_threshold: float = 0.15   # lower bar for alarm/siren/horn/knock/...
    yamnet_min_frames: int = 2              # general sounds need >= 2 frames; safety sounds need 1
    yamnet_merge_gap_s: float = 1.0
    yamnet_report_speech_labels: bool = False
    # --- speech branch ---
    enable_transcription: bool = True
    enable_noise_reduction: bool = False    # DeepFilterNet per utterance (costly)
    vad_threshold: float = 0.5
    min_speech_s: float = 0.25
    min_silence_s: float = 0.6
    preroll_s: float = 0.3
    max_utterance_s: float = 20.0           # Whisper window is 30 s; forced split above this
    forced_split_overlap_s: float = 0.5
    partial_interval_s: float = 4.0         # 0 disables partial hypotheses
    # --- speaker branch ---
    enable_diarization: bool = True
    diar_window_s: float = 30.0
    diar_first_s: float = 10.0               # first pass after this much audio (later passes: diar_interval_s)
    finals_kept: int = 500                  # transcript records kept for late speaker updates
    diar_interval_s: float = 20.0
    diar_min_speech_s: float = 3.0          # do not diarize windows with less speech than this
    speaker_assign_min_coverage: float = 0.6
    speaker_overlap_min_coverage: float = 0.2
    speaker_match_min_overlap_s: float = 0.5
    # --- overload ---
    degraded_asr_depth: int = 3
    degraded_behind_s: float = 15.0
    shutdown_timeout_s: float = 10.0

    def validate(self) -> None:
        if self.env_chunk_s < YAMNET_PATCH_S:
            raise ValueError("env_chunk_s must be >= 0.96 s")
        if not 0 < self.env_hop_s <= self.env_chunk_s:
            raise ValueError("env_hop_s must be in (0, env_chunk_s]")
        if self.max_utterance_s > 30:
            raise ValueError("max_utterance_s must be <= 30 (Whisper window)")
        for n in ("raw_queue_blocks", "speech_queue_blocks", "env_queue_chunks",
                  "asr_queue_items", "output_queue_events"):
            if getattr(self, n) < 1:
                raise ValueError(f"{n} must be >= 1")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def for_mode(mode: str, **overrides: Any) -> "LiveConfig":
        if mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose from {sorted(MODES)}")
        cfg = replace(LiveConfig(mode=mode), **MODES[mode])
        cfg = replace(cfg, **overrides)
        cfg.validate()
        return cfg


MODES: Dict[str, Dict[str, Any]] = {
    "balanced": {},
    "accuracy": {"enable_noise_reduction": True, "partial_interval_s": 3.0,
                 "diar_interval_s": 15.0},
    "low_resource": {"partial_interval_s": 0.0, "enable_diarization": False,
                     "enable_noise_reduction": False, "env_chunk_s": 4.32,
                     "env_hop_s": 3.84, "asr_queue_items": 2},
}
