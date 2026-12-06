"""
Reusable validation and metadata for input recordings (read-only).

The recording is only ever opened for reading. Its SHA-256 hash is stored so
the pipeline can prove afterwards that the original file was not modified.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from .exceptions import InputValidationError
from .schemas import SUPPORTED_EXTENSIONS

PathLike = Union[str, Path]

MIN_DURATION_SECONDS = 0.1        # shorter recordings cannot be processed meaningfully
_BLOCK_FRAMES = 65_536            # read in blocks: memory use stays small for long files


def sha256_of_file(path: PathLike) -> str:
    """SHA-256 of a file, read in 1 MB chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_audio_file(audio_path: PathLike) -> Dict[str, Any]:
    """
    Validate a recording and return its metadata.

    Checks: file exists, is a file, supported extension, non-empty, readable
    by soundfile, positive sample rate and channel count, at least
    MIN_DURATION_SECONDS long, and contains only finite sample values
    (no NaN / infinity).

    Raises:
        InputValidationError with a readable message if any check fails.

    Returns a dict with: file_name, extension, format, subtype,
    duration_seconds, sample_rate, channels, frames, file_size_bytes, sha256,
    peak_amplitude, rms_dbfs, warnings (list of str).
    """
    import soundfile as sf  # imported here so the module imports without audio libs

    path = Path(audio_path)
    if not path.exists():
        raise InputValidationError(f"Audio file not found: {path.name}")
    if not path.is_file():
        raise InputValidationError(f"Not a file: {path.name}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InputValidationError(
            f"Unsupported audio format '{ext or '(none)'}' for {path.name}. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}. "
            f"Convert other formats first, e.g.: ffmpeg -i input.m4a output.wav"
        )

    size = path.stat().st_size
    if size == 0:
        raise InputValidationError(f"Audio file is empty (0 bytes): {path.name}")

    try:
        info = sf.info(str(path))
    except Exception as exc:  # corrupted header / not really audio
        raise InputValidationError(
            f"Audio file could not be read (corrupted or not audio): {path.name} "
            f"({type(exc).__name__})"
        ) from exc

    if info.samplerate <= 0 or info.channels <= 0:
        raise InputValidationError(
            f"Invalid audio header in {path.name}: sample_rate={info.samplerate}, "
            f"channels={info.channels}"
        )

    # Read all samples in blocks to check values and compute simple levels.
    frames, peak, sum_sq, n_values = 0, 0.0, 0.0, 0
    try:
        for block in sf.blocks(str(path), blocksize=_BLOCK_FRAMES, dtype="float32",
                               always_2d=True):
            if not np.all(np.isfinite(block)):
                raise InputValidationError(
                    f"Audio contains invalid sample values (NaN or infinity): {path.name}"
                )
            frames += block.shape[0]
            if block.size:
                peak = max(peak, float(np.max(np.abs(block))))
                sum_sq += float(np.sum(block.astype(np.float64) ** 2))
                n_values += block.size
    except InputValidationError:
        raise
    except Exception as exc:
        raise InputValidationError(
            f"Audio data could not be decoded: {path.name} ({type(exc).__name__}: {exc})"
        ) from exc

    if frames == 0:
        raise InputValidationError(f"Audio file contains no samples: {path.name}")

    duration = frames / float(info.samplerate)
    if duration < MIN_DURATION_SECONDS:
        raise InputValidationError(
            f"Audio is too short ({duration:.3f} s, minimum {MIN_DURATION_SECONDS} s): {path.name}"
        )

    rms = math.sqrt(sum_sq / n_values) if n_values else 0.0
    rms_dbfs = round(20.0 * math.log10(rms), 2) if rms > 0 else None

    warnings: List[str] = []
    if peak == 0.0:
        warnings.append("Recording is completely silent (all samples are zero).")
    elif rms_dbfs is not None and rms_dbfs < -60.0:
        warnings.append(f"Recording is very quiet (RMS {rms_dbfs} dBFS).")
    if peak > 1.0:
        warnings.append(f"Sample values exceed full scale (peak {peak:.3f}); audio may be clipped.")

    return {
        "file_name": path.name,
        "extension": ext,
        "format": info.format,
        "subtype": info.subtype,
        "duration_seconds": round(duration, 3),
        "sample_rate": int(info.samplerate),
        "channels": int(info.channels),
        "frames": int(frames),
        "file_size_bytes": int(size),
        "sha256": sha256_of_file(path),
        "peak_amplitude": round(peak, 6),
        "rms_dbfs": rms_dbfs,
        "warnings": warnings,
    }
