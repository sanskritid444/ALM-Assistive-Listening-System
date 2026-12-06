"""
Quick manual test of the fine-tuned Whisper model.

Usage (from the member1_audio_ml folder):
    python tests/test_whisper.py                      # every file in sample_audio/
    python tests/test_whisper.py clip01.wav           # one file from sample_audio/
    python tests/test_whisper.py a.wav b.mp3 D:/rec/  # several files and/or folders
    python tests/test_whisper.py --device cpu         # force CPU

Exit code is 0 only if the model loaded and every file was transcribed.
This is a command-line script, not a pytest test suite.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from models.whisper_loader import (AudioLoadError, WhisperService,  # noqa: E402
                                   WhisperServiceError)

SUPPORTED = ", ".join(sorted(config.SUPPORTED_AUDIO_EXTENSIONS))


def audio_files_in(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir()
                  if f.is_file() and f.suffix.lower() in config.SUPPORTED_AUDIO_EXTENSIONS)


def resolve_inputs(args: list[str]) -> tuple[list[Path], list[str]]:
    """Return (files to process, input errors)."""
    if not args:
        files = audio_files_in(config.SAMPLE_AUDIO_DIR) if config.SAMPLE_AUDIO_DIR.is_dir() else []
        if not files:
            sys.exit(
                f"[INFO] No audio files found in:\n    {config.SAMPLE_AUDIO_DIR}\n\n"
                f"Place one or more recordings there and run again.\n"
                f"Supported formats: {SUPPORTED} (M4A/AAC/WEBM/MP4 need FFmpeg)\n"
                f"Any sample rate, mono or stereo: audio is converted to 16 kHz mono.\n"
                f"Best for testing: WAV, clear speech, under 30 s per clip."
            )
        return files, []

    files, errors = [], []
    for a in args:
        p = Path(a).expanduser()
        if not p.exists() and (config.SAMPLE_AUDIO_DIR / a).exists():
            p = config.SAMPLE_AUDIO_DIR / a
        if p.is_dir():
            found = audio_files_in(p)
            files.extend(found) if found else errors.append(f"No supported audio files in folder: {p}")
        elif p.exists():
            files.append(p)
        else:
            errors.append(f"Not found: {a} (looked in the current folder and {config.SAMPLE_AUDIO_DIR})")
    return files, errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe audio with the local fine-tuned Whisper model.")
    ap.add_argument("audio", nargs="*", help="Files or folders (names are also looked up in sample_audio/)")
    ap.add_argument("--device", default=config.DEVICE, help="auto | cpu | cuda  (default: auto)")
    ap.add_argument("--cpu", action="store_true", help="Shortcut for --device cpu")
    args = ap.parse_args()

    files, input_errors = resolve_inputs(args.audio)
    for e in input_errors:
        print(f"[ERROR] {e}")
    if not files:
        return 1

    print("=" * 70)
    print("Loading fine-tuned Whisper model ...")
    t0 = time.perf_counter()
    try:
        service = WhisperService(device="cpu" if args.cpu else args.device)
    except WhisperServiceError as exc:
        print(f"[ERROR] Model could not be loaded. Nothing was transcribed.\n{exc}")
        return 1
    load_time = time.perf_counter() - t0
    print(f"Model folder : {service.model_dir}")
    print(f"Device       : {service.device_name}  ({str(service.dtype).replace('torch.', '')})")
    print(f"Load time    : {load_time:.2f} s")
    if service.generation_notes:
        print(f"Generation   : {'; '.join(service.generation_notes)}")
    service.warmup()
    print("=" * 70)

    ok, failed, total_audio, total_infer = 0, len(input_errors), 0.0, 0.0
    for path in files:
        print(f"\nFile         : {path.name}")
        try:
            r = service.transcribe_detailed(path)
        except AudioLoadError as exc:
            print(f"Status       : FAILED (audio)\n{exc}")
            failed += 1
            continue
        except WhisperServiceError as exc:
            print(f"Status       : FAILED (model)\n{exc}")
            failed += 1
            continue

        ok += 1
        total_audio += r.audio_seconds
        total_infer += r.inference_seconds
        windows = f"  [{r.num_windows} overlapping 30 s windows]" if r.num_windows > 1 else ""
        print(f"Duration     : {r.audio_seconds:.2f} s{windows}")
        print(f"Time taken   : {r.inference_seconds:.2f} s  (real-time factor {r.real_time_factor:.3f})")
        if r.silent:
            print("Status       : OK - recording is silent, no speech to transcribe")
        elif not r.text:
            print("Status       : OK - model returned no text (no recognisable speech)")
        else:
            print("Status       : OK")
        print(f"Transcription: {r.text}")

    print("\n" + "=" * 70)
    print(f"Succeeded: {ok}   Failed: {failed}")
    if ok:
        print(f"Audio total: {total_audio:.1f} s   Inference total: {total_infer:.1f} s   "
              f"Average RTF: {total_infer / total_audio:.3f}")
    return 0 if failed == 0 and ok > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
