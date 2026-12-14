"""
Run the ALM audio pipeline on one recording.

From the project root in PowerShell:

    .\\venv\\Scripts\\Activate.ps1
    python scripts\\run_pipeline.py --input sample_audio\\test11.wav
    python scripts\\run_pipeline.py --input sample_audio\\test11.wav --disable-diarization --disable-yamnet
    python scripts\\run_pipeline.py --input sample_audio\\test11.wav --diarization-source original

Exit codes:
    0  success          every enabled stage succeeded
    3  partial_success  at least one stage failed, others produced results
    1  failed           invalid input, or every enabled stage failed
    2  bad command-line arguments (argparse)
    4  results could not be written (output folder problem)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import AudioPipeline, PipelineConfig  # noqa: E402
from pipeline.exceptions import OutputDirectoryError, PipelineConfigError  # noqa: E402

EXIT_CODES = {"success": 0, "partial_success": 3, "failed": 1}


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="ALM Member 1 audio pipeline: noise reduction, VAD, Whisper, "
                    "pyannote and YAMNet on one recording.",
        epilog="Exit codes: 0 success, 3 partial_success, 1 failed, 2 bad arguments, 4 output error.")
    ap.add_argument("--input", required=True, help="Audio file (.wav, .flac, .ogg, .mp3). Never modified.")
    ap.add_argument("--output-dir", default=None,
                    help="Parent folder for run folders (default: results\\pipeline)")
    ap.add_argument("--disable-noise-reduction", action="store_true",
                    help="Skip DeepFilterNet2; speech stages use the original audio")
    ap.add_argument("--disable-vad", action="store_true", help="Skip Silero VAD")
    ap.add_argument("--disable-transcription", action="store_true", help="Skip Whisper")
    ap.add_argument("--disable-diarization", action="store_true", help="Skip pyannote")
    ap.add_argument("--disable-yamnet", action="store_true", help="Skip YAMNet")
    ap.add_argument("--diarization-source", choices=("enhanced", "original"), default="enhanced",
                    help="Audio given to pyannote (default: enhanced)")
    ap.add_argument("--no-speech-fallback", action="store_true",
                    help="If noise reduction fails, do NOT run speech stages on the original audio")
    ap.add_argument("--yamnet-top-k", type=int, default=10,
                    help="YAMNet classes kept per 0.96 s patch (default 10)")
    ap.add_argument("--yamnet-threshold", type=float, default=None,
                    help="Optional extra filtered view of YAMNet patches (0-1). Raw output is always kept.")
    ap.add_argument("--quiet", action="store_true",
                    help="Only print the combined JSON path (module messages still appear)")
    ap.add_argument("--print-json", action="store_true",
                    help="Print the combined JSON to the console at the end")
    return ap.parse_args(argv)


def print_summary(result) -> None:
    d = result.data
    print("\n" + "=" * 64)
    print(f"Status : {d['status'].upper()}")
    print(f"Input  : {d['input'].get('file_name', '?')}  "
          f"({d['input'].get('duration_seconds', '?')} s, {d['input'].get('sample_rate', '?')} Hz, "
          f"{d['input'].get('channels', '?')} ch)")
    print("-" * 64)
    for stage, section in d["processing"].items():
        extra = ""
        if section["status"] == "success":
            if stage == "vad":
                extra = f"{section['speech_segment_count']} speech segments"
            elif stage == "transcription":
                text = section["text"] or ""
                extra = (text[:60] + "...") if len(text) > 60 else (text or "(no speech)")
            elif stage == "diarization":
                extra = f"{section['speaker_count']} speaker label(s), {section['segment_count']} turns"
            elif stage == "environmental_sounds":
                top = (d["summary"]["top_environmental_sounds"] or [])[:3]
                extra = ", ".join(f"{t['sound']} {t['max_confidence']:.0%}" for t in top) + "  [experimental]"
            elif stage == "noise_reduction":
                extra = section["output_file"]
        elif section["status"] == "failed":
            first_line = section["error"]["message"].splitlines()[0] if section["error"]["message"] else ""
            extra = f"{section['error']['error_type']}: {first_line[:70]}"
        else:
            extra = "; ".join(section["notes"])
        src = f"[{section['source']}]" if section["source"] else ""
        print(f"{stage:21s} {section['status']:8s} {src:11s} {extra}")
    for w in d["warnings"]:
        print(f"WARNING: {w}")
    print("=" * 64)


def main(argv=None) -> int:
    args = parse_args(argv)
    for stream in (sys.stdout, sys.stderr):     # never crash on odd characters in a Windows console
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING if args.quiet else logging.INFO)   # tracebacks: pipeline.log only
    console.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    logging.getLogger().addHandler(console)
    try:
        config = PipelineConfig(
            enable_noise_reduction=not args.disable_noise_reduction,
            enable_vad=not args.disable_vad,
            enable_transcription=not args.disable_transcription,
            enable_diarization=not args.disable_diarization,
            enable_yamnet=not args.disable_yamnet,
            diarization_source=args.diarization_source,
            speech_fallback_to_original=not args.no_speech_fallback,
            yamnet_top_k=args.yamnet_top_k,
            yamnet_threshold=args.yamnet_threshold,
        )
        pipeline = AudioPipeline(config)
    except PipelineConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        result = pipeline.run(args.input, output_dir=args.output_dir)
    except OutputDirectoryError as exc:
        print(f"Output error: {exc}", file=sys.stderr)
        return 4

    if not args.quiet:
        print_summary(result)
    if args.print_json:
        print(json.dumps(result.data, indent=2, ensure_ascii=False))
    print(f"Combined JSON: {result.combined_json_path}")
    return EXIT_CODES[result.status]


if __name__ == "__main__":
    sys.exit(main())
