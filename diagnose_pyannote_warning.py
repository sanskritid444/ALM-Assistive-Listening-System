r"""Find exactly where pyannote's "std(): degrees of freedom is <= 0" warning is raised.

  python scripts\diagnose_pyannote_warning.py --input sample_audio\test11.wav
  python scripts\diagnose_pyannote_warning.py --input sample_audio\test11.wav --enhanced path\to\enhanced_audio.wav

The warning is turned into an exception (it is NOT hidden), so the full call stack
shows which layer produced it. Needs the same environment/HF login as the pipeline.
In pyannote.audio 3.4.0 the only std() call is StatsPool.forward() when no weights are
given: std over a frame axis of length 1 has no degrees of freedom (result NaN).
"""
import argparse
import sys
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--enhanced")
    args = ap.parse_args()
    import soundfile as sf
    from audio_processing.diarization_processor import DiarizationProcessor
    proc = DiarizationProcessor()
    for label, path in (("original", args.input), ("enhanced", args.enhanced)):
        if not path:
            continue
        info = sf.info(path)
        print(f"\n== {label}: {info.samplerate} Hz, {info.channels} ch, {info.duration:.2f} s")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=r"std\(\): degrees of freedom")
            try:
                turns = proc.diarize(path)
                print(f"   no std() warning; {len(turns)} turns, {len({t['speaker'] for t in turns})} speaker labels")
            except Exception:
                print("   std() warning raised at:")
                traceback.print_exc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
