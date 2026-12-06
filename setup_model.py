"""
Extract the fine-tuned Whisper ZIP into models/whisper/ and check its files.

Usage (from the member1_audio_ml folder):
    python setup_model.py                        # looks for whisper-small-indian-en.zip
    python setup_model.py path/to/your_model.zip # or pass the ZIP explicitly

Safety:
  * Never overwrites existing files in models/whisper/ (aborts instead).
  * Never deletes anything; the ZIP is left where it is.
  * Rejects ZIP entries that would extract outside the target folder.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import config
from models.whisper_loader import (ModelNotFoundError, find_model_dir,
                                   validate_model_dir)


def locate_zip(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_file():
            sys.exit(f"[ERROR] ZIP not found: {p}")
        return p

    search_dirs = [config.BASE_DIR, config.MODELS_DIR, config.WHISPER_MODEL_DIR,
                   config.PROJECT_ROOT]
    for d in search_dirs:
        p = d / config.MODEL_ZIP_NAME
        if p.is_file():
            return p

    sys.exit(
        f"[ERROR] '{config.MODEL_ZIP_NAME}' was not found.\n"
        f"Download it from your Kaggle notebook's Output tab and place it here:\n"
        f"    {config.BASE_DIR / config.MODEL_ZIP_NAME}\n"
        f"then run this script again. (Or pass a path: python setup_model.py <zip>)"
    )


def common_top_folder(names: list[str]) -> str | None:
    """If every entry sits under one top-level folder, return its name."""
    tops = {n.split("/", 1)[0] for n in names if n.strip("/")}
    if len(tops) == 1:
        top = tops.pop()
        if all(n.startswith(top + "/") for n in names if n.strip("/")):
            return top
    return None


def extract(zip_path: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile:
        sys.exit(f"[ERROR] {zip_path.name} is not a valid ZIP (incomplete download?). Re-download it.")
    with zf:
        members = [m for m in zf.infolist()
                   if not m.is_dir() and "__MACOSX" not in m.filename
                   and not Path(m.filename).name.startswith("._")]
        names = [m.filename for m in members]
        top = common_top_folder(names)  # flatten a single wrapper folder

        plan = []
        for m in members:
            rel = m.filename[len(top) + 1:] if top else m.filename
            dest = (target / rel).resolve()
            if target.resolve() not in dest.parents:
                sys.exit(f"[ERROR] Unsafe path in ZIP, refusing to extract: {m.filename}")
            plan.append((m, dest))

        clashes = [d for _, d in plan if d.exists()]
        if clashes:
            print("[INFO] These files already exist in models/whisper/ and will NOT be overwritten:")
            for c in clashes[:20]:
                print("   ", c.relative_to(target))
            sys.exit("[ABORT] Move or remove the existing files yourself if you want to re-extract.")

        total = sum(m.file_size for m, _ in plan)
        free = shutil.disk_usage(target).free
        if free < total * 1.05:
            sys.exit(f"[ERROR] Not enough disk space: need {total / 1e9:.2f} GB, "
                     f"{free / 1e9:.2f} GB free.")

        # Extract into a temporary folder first (CRC is verified while reading),
        # then move into place, so a failure never leaves half-written model files.
        staging = Path(tempfile.mkdtemp(prefix=".extract_", dir=target.parent))
        print(f"[INFO] Extracting {len(plan)} files ({total / 1e6:.1f} MB) from {zip_path.name}")
        try:
            for m, dest in plan:
                tmp = staging / dest.relative_to(target.resolve())
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            for _, dest in plan:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(staging / dest.relative_to(target.resolve())), str(dest))
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            sys.exit(f"[ERROR] Extraction failed ({exc}). The ZIP may be corrupted; "
                     f"re-download it. Nothing was written to {target}.")
        finally:
            shutil.rmtree(staging, ignore_errors=True)   # only our own temp folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("zip", nargs="?", help="Path to the model ZIP (optional)")
    args = parser.parse_args()

    # Already set up? Then do nothing.
    try:
        existing = find_model_dir(config.WHISPER_MODEL_DIR)
        validate_model_dir(existing)
        print(f"[OK] A complete model is already present in: {existing}")
        list_files(existing)
        return
    except ModelNotFoundError as exc:
        has_files = any(p.is_file() and p.name != ".gitkeep"
                        for p in config.WHISPER_MODEL_DIR.rglob("*"))
        if has_files and not args.zip:
            # Something is already there but it is not usable as-is: explain, don't guess.
            sys.exit(f"[ERROR] models/whisper/ already has files, but:\n{exc}")

    zip_path = locate_zip(args.zip)
    extract(zip_path, config.WHISPER_MODEL_DIR)

    try:
        model_dir = find_model_dir(config.WHISPER_MODEL_DIR)
        validate_model_dir(model_dir)
    except ModelNotFoundError as exc:
        sys.exit(f"[ERROR] Extracted, but the model is incomplete:\n{exc}")

    print(f"[OK] Model ready in: {model_dir}")
    list_files(model_dir)


def list_files(folder: Path) -> None:
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.name != ".gitkeep":
            print(f"    {f.name:40s} {f.stat().st_size / 1e6:9.2f} MB")


if __name__ == "__main__":
    main()
