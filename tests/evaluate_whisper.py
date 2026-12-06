"""
Evaluate the fine-tuned Whisper model with WER and CER (jiwer) on a
held-out test set: AESRC recordings NOT used for training or validation.

Input CSV (UTF-8), one row per recording:
    audio_path,reference
    test/spk01_001.wav,I would like to book a ticket to Chennai
    test/spk02_014.wav,please call me back after five

  * `audio_path` may be absolute or relative to the CSV file's folder.
  * Accepted column aliases: audio_path/path/audio/file/filename/file_path and
    reference/text/transcript/transcription/sentence.

Usage (from the member1_audio_ml folder):
    python tests/evaluate_whisper.py --csv test_set.csv
    python tests/evaluate_whisper.py --csv test_set.csv --train-csv train.csv --val-csv val.csv
    python tests/evaluate_whisper.py --csv test_set.csv --normalizer whisper
    python tests/evaluate_whisper.py --csv test_set.csv --limit 20 --device cpu

Outputs (in evaluation_results/):
    eval_<timestamp>_per_file.csv   reference, prediction, per-file WER/CER, timing
    eval_<timestamp>_summary.json   corpus WER/CER, S/D/I, timing, settings, versions
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import unicodedata
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config  # noqa: E402
from models.whisper_loader import WhisperService, WhisperServiceError  # noqa: E402

try:
    import jiwer
except ImportError:
    sys.exit("[ERROR] jiwer is not installed. Run: pip install -r requirements.txt")

AUDIO_COLS = ("audio_path", "path", "audio", "file", "filename", "file_path")
TEXT_COLS = ("reference", "text", "transcript", "transcription", "sentence")


# ---------------------------------------------------------------------------
# Text normalization (applied identically to reference and prediction)
# ---------------------------------------------------------------------------
def basic_normalize(text: str) -> str:
    """Lowercase, drop punctuation, collapse spaces. Keeps apostrophes inside words."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = re.sub(r"[‘’`]", "'", text)
    text = re.sub(r"[^\w\s']", " ", text)          # punctuation -> space
    text = re.sub(r"(?<!\w)'|'(?!\w)", " ", text)  # stray quotes
    text = text.replace("_", " ")
    return re.sub(r"\s+", " ", text).strip()


def make_normalizer(kind: str, model_dir: Path):
    if kind == "none":
        return lambda s: re.sub(r"\s+", " ", str(s)).strip()
    if kind == "basic":
        return basic_normalize
    # "whisper": OpenAI's English normalizer (numbers -> digits, British -> American
    # spelling, contractions, fillers removed), as used for published Whisper WERs.
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
    mapping_file = model_dir / "normalizer.json"
    mapping = json.loads(mapping_file.read_text(encoding="utf-8")) if mapping_file.is_file() else {}
    if not mapping:
        print("[WARN] normalizer.json not in the model folder: British/American spelling "
              "will not be unified by the whisper normalizer.")
    norm = EnglishTextNormalizer(mapping)
    return lambda s: norm(str(s)).strip()


# ---------------------------------------------------------------------------
# CSV handling
# ---------------------------------------------------------------------------
def pick_column(df: pd.DataFrame, options: tuple[str, ...], kind: str) -> str:
    lower = {c.lower().strip(): c for c in df.columns}
    for opt in options:
        if opt in lower:
            return lower[opt]
    sys.exit(f"[ERROR] CSV has no {kind} column. Found: {list(df.columns)}. "
             f"Use one of: {', '.join(options)}")


def read_manifest(csv_path: Path, need_text: bool = True) -> pd.DataFrame:
    if not csv_path.is_file():
        sys.exit(f"[ERROR] CSV not found: {csv_path}")
    try:
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:
        sys.exit(f"[ERROR] Could not read CSV {csv_path}: {exc}")
    if df.empty:
        sys.exit(f"[ERROR] CSV is empty: {csv_path}")

    a = pick_column(df, AUDIO_COLS, "audio path")
    cols = {a: "audio_path"}
    if need_text:
        cols[pick_column(df, TEXT_COLS, "reference text")] = "reference"
    df = df.rename(columns=cols)[list(cols.values())]

    def resolve(p: str) -> str:
        p = Path(p.strip()).expanduser()
        return str(p if p.is_absolute() else (csv_path.parent / p).resolve())

    df["audio_path"] = df["audio_path"].map(resolve)
    return df


def file_key(p: str) -> str:
    return Path(p).name.lower()


def check_test_set(test_df: pd.DataFrame, others: dict[str, Path | None]) -> None:
    """Abort on duplicate test rows or any overlap with the train/val manifests."""
    keys = test_df["audio_path"].map(file_key)
    dupes = keys[keys.duplicated()].unique()
    if len(dupes):
        sys.exit(f"[ERROR] {len(dupes)} file(s) appear more than once in the test CSV, e.g. "
                 f"{', '.join(dupes[:5])}. Duplicates would count twice in WER/CER.")

    test_names = set(keys)
    for label, path in others.items():
        if path is None:
            continue
        other = read_manifest(path, need_text=False)
        overlap = test_names & set(other["audio_path"].map(file_key))
        if overlap:
            sys.exit(f"[ERROR] {len(overlap)} test file(s) also appear in the {label} set "
                     f"({path.name}), e.g. {', '.join(sorted(overlap)[:10])}.\n"
                     f"Remove them so the test set is truly held out.")
        print(f"[OK] No overlap between test set and {label} set ({len(other)} files checked).")


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {"python": platform.python_version()}
    for pkg in ("torch", "transformers", "jiwer", "librosa", "soundfile"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def save_results(rows: list[dict], summary: dict | None, out_dir: Path, stamp: str,
                 partial: bool = False) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "_PARTIAL" if partial else ""
    per_file = out_dir / f"eval_{stamp}{tag}_per_file.csv"
    pd.DataFrame(rows).to_csv(per_file, index=False, encoding="utf-8")
    summary_path = None
    if summary is not None:
        summary_path = out_dir / f"eval_{stamp}{tag}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return per_file, summary_path


def build_summary(ok: pd.DataFrame, results: pd.DataFrame, service: WhisperService,
                  args, csv_path: Path) -> dict:
    refs, hyps = ok["reference_normalized"].tolist(), ok["prediction_normalized"].tolist()
    # Corpus-level metrics: total errors / total reference words (or characters).
    # This is the standard way to report WER/CER, not the mean of per-file scores.
    w = jiwer.process_words(refs, hyps)
    c = jiwer.process_characters(refs, hyps)
    n_ref_words = w.hits + w.substitutions + w.deletions
    n_ref_chars = c.hits + c.substitutions + c.deletions
    failed = results[results["status"] != "ok"]
    infer = ok["inference_seconds"]
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_dir": str(service.model_dir),
        "device": service.device_name,
        "test_csv": str(csv_path),
        "normalizer": args.normalizer,
        "generation_kwargs": {k: v for k, v in service._gen_kwargs.items()},
        "generation_notes": service.generation_notes,
        "recordings_in_csv": int(len(results)),
        "recordings_evaluated": int(len(ok)),
        "recordings_failed": int(len(failed)),
        "failed_files": failed[["audio_path", "error"]].to_dict("records"),
        "wer": round(w.wer, 4),
        "cer": round(c.cer, 4),
        "words": {"reference_words": n_ref_words, "hits": w.hits,
                  "substitutions": w.substitutions, "deletions": w.deletions,
                  "insertions": w.insertions},
        "characters": {"reference_chars": n_ref_chars, "hits": c.hits,
                       "substitutions": c.substitutions, "deletions": c.deletions,
                       "insertions": c.insertions},
        "mean_per_file_wer": round(float(ok["wer"].mean()), 4),
        "median_per_file_wer": round(float(ok["wer"].median()), 4),
        "total_audio_seconds": round(float(ok["audio_seconds"].sum()), 2),
        "total_inference_seconds": round(float(infer.sum()), 2),
        "avg_inference_seconds_per_recording": round(float(infer.mean()), 3),
        "real_time_factor": round(float(infer.sum() / max(ok["audio_seconds"].sum(), 1e-9)), 4),
        "versions": versions(),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="WER/CER evaluation of the fine-tuned Whisper model.")
    ap.add_argument("--csv", required=True, help="Held-out test CSV (audio_path,reference)")
    ap.add_argument("--train-csv", help="Training manifest, to verify there is no overlap")
    ap.add_argument("--val-csv", help="Validation manifest, to verify there is no overlap")
    ap.add_argument("--normalizer", choices=("basic", "whisper", "none"), default="basic",
                    help="basic = lowercase + no punctuation (default); whisper = OpenAI "
                         "EnglishTextNormalizer; none = raw text")
    ap.add_argument("--limit", type=int, help="Only evaluate the first N rows (smoke test)")
    ap.add_argument("--device", default=config.DEVICE, help="auto | cpu | cuda")
    ap.add_argument("--cpu", action="store_true", help="Shortcut for --device cpu")
    ap.add_argument("--strict", action="store_true",
                    help="Exit with an error if any recording fails to load/transcribe")
    ap.add_argument("--output-dir", default=str(config.EVALUATION_RESULTS_DIR))
    args = ap.parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    df = read_manifest(csv_path)
    check_test_set(df, {
        "training": Path(args.train_csv).expanduser().resolve() if args.train_csv else None,
        "validation": Path(args.val_csv).expanduser().resolve() if args.val_csv else None,
    })
    if not (args.train_csv or args.val_csv):
        print("[NOTE] Pass --train-csv/--val-csv to verify the test set is held out.")

    if args.limit:
        df = df.head(args.limit)
    empty_refs = df["reference"].str.strip() == ""
    if empty_refs.any():
        print(f"[WARN] Skipping {int(empty_refs.sum())} row(s) with an empty reference.")
        df = df[~empty_refs]
    if df.empty:
        sys.exit("[ERROR] No usable rows to evaluate.")

    try:
        service = WhisperService(device="cpu" if args.cpu else args.device)
    except WhisperServiceError as exc:
        print(f"[ERROR] Model could not be loaded; no evaluation was run.\n{exc}")
        return 1
    norm = make_normalizer(args.normalizer, service.model_dir)
    print(f"Model     : {service.model_dir}\nDevice    : {service.device_name}\n"
          f"Normalizer: {args.normalizer}\nRows      : {len(df)}\n")
    service.warmup()  # keep CUDA start-up out of the timing

    out_dir = Path(args.output_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows: list[dict] = []
    try:
        for i, r in enumerate(df.itertuples(index=False), 1):
            row = {"audio_path": r.audio_path, "reference": r.reference, "prediction": "",
                   "reference_normalized": norm(r.reference), "prediction_normalized": "",
                   "audio_seconds": None, "inference_seconds": None,
                   "wer": None, "cer": None, "status": "ok", "error": ""}
            try:
                res = service.transcribe_detailed(r.audio_path)
                row.update(prediction=res.text, prediction_normalized=norm(res.text),
                           audio_seconds=round(res.audio_seconds, 3),
                           inference_seconds=round(res.inference_seconds, 4))
            except WhisperServiceError as exc:
                row.update(status="failed", error=" | ".join(str(exc).splitlines()))

            if row["status"] == "ok" and not row["reference_normalized"]:
                row.update(status="skipped", error="reference is empty after normalization")
            if row["status"] == "ok":
                row["wer"] = round(jiwer.wer(row["reference_normalized"], row["prediction_normalized"]), 4)
                row["cer"] = round(jiwer.cer(row["reference_normalized"], row["prediction_normalized"]), 4)
                status = f"WER {row['wer']:.3f}  CER {row['cer']:.3f}  {row['inference_seconds']:.2f}s"
            else:
                status = f"{row['status'].upper()}: {row['error'][:90]}"
            rows.append(row)
            print(f"[{i}/{len(df)}] {Path(r.audio_path).name:40.40s} {status}")
    except KeyboardInterrupt:
        per_file, _ = save_results(rows, None, out_dir, stamp, partial=True)
        print(f"\n[INTERRUPTED] Partial per-file results saved to {per_file}. No summary written.")
        return 130

    results = pd.DataFrame(rows)
    ok = results[results["status"] == "ok"]
    if ok.empty:
        save_results(rows, None, out_dir, stamp)
        print("[ERROR] No recording could be evaluated; no metrics computed. See messages above.")
        return 1

    summary = build_summary(ok, results, service, args, csv_path)
    per_file, summary_path = save_results(rows, summary, out_dir, stamp)

    n_fail = summary["recordings_failed"] + int((results["status"] == "skipped").sum())
    wd = summary["words"]
    print("\n" + "=" * 70)
    print(f"Recordings evaluated : {summary['recordings_evaluated']} of {summary['recordings_in_csv']}")
    print(f"WER                  : {summary['wer']:.4f}  ({summary['wer'] * 100:.2f}%)")
    print(f"CER                  : {summary['cer']:.4f}  ({summary['cer'] * 100:.2f}%)")
    print(f"Substitutions        : {wd['substitutions']}")
    print(f"Deletions            : {wd['deletions']}")
    print(f"Insertions           : {wd['insertions']}")
    print(f"Reference words      : {wd['reference_words']}")
    print(f"Avg inference time   : {summary['avg_inference_seconds_per_recording']:.3f} s / recording"
          f"   (RTF {summary['real_time_factor']:.3f}, {summary['device']})")
    if n_fail:
        print(f"\n[WARNING] {n_fail} recording(s) were NOT scored (failed to load/transcribe or "
              f"empty reference). WER/CER above exclude them; see failed_files in the summary.")

    worst = ok.sort_values("wer", ascending=False).head(5)
    print("\nHighest-WER recordings:")
    for w in worst.itertuples():
        print(f"  {w.wer:.3f}  {Path(w.audio_path).name}\n"
              f"         REF: {w.reference_normalized}\n         HYP: {w.prediction_normalized}")
    print(f"\nSaved: {per_file}\n       {summary_path}")
    return 1 if (args.strict and n_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
