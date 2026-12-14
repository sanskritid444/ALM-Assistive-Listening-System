"""
Local loader + inference service for the fine-tuned Whisper Small
(Indian-accented English) model.

Usage:
    from models.whisper_loader import WhisperService

    service = WhisperService()              # loads the model once
    text = service.transcribe("sample_audio/clip.wav")
    result = service.transcribe_detailed("sample_audio/clip.wav")  # text + timings

The model is loaded ONLY from the local folder (models/whisper/ by default)
with local_files_only=True. There is intentionally no fallback to
openai/whisper-small or any other downloaded model.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

# Make `import config` work whether this file is imported as part of the
# package or run from another working directory.
_BASE_DIR = Path(__file__).resolve().parent.parent
if str(_BASE_DIR) not in sys.path:
    sys.path.insert(0, str(_BASE_DIR))

import config  # noqa: E402

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


# ---------------------------------------------------------------------------
# Errors with clear, user-facing messages
# ---------------------------------------------------------------------------
class WhisperServiceError(Exception):
    """Base class for all errors raised by this module."""


class ModelNotFoundError(WhisperServiceError):
    """The model folder or one of its required files is missing."""


class ModelLoadError(WhisperServiceError):
    """The files exist but Transformers could not load them."""


class AudioLoadError(WhisperServiceError):
    """The audio file is missing, unsupported, empty or corrupted."""


class TranscriptionError(WhisperServiceError):
    """Something failed while running the model."""


# ---------------------------------------------------------------------------
# Model folder discovery / validation
# ---------------------------------------------------------------------------
_SINGLE_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
_SHARD_INDEX_FILES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
# transformers 4.x writes preprocessor_config.json; 5.x may write processor_config.json
_PREPROCESSOR_FILES = ("preprocessor_config.json", "processor_config.json")
_TOKENIZER_FILE_SETS = (("tokenizer.json",), ("vocab.json", "merges.txt"))
_MIN_WEIGHT_BYTES = 100_000        # smaller = Git-LFS pointer / stub (real file is ~480-970 MB)


def _has_weights(folder: Path) -> bool:
    return any((folder / n).is_file() for n in _SINGLE_WEIGHT_FILES + _SHARD_INDEX_FILES)


def _is_adapter_only(folder: Path) -> bool:
    return (folder / "adapter_config.json").is_file() and not _has_weights(folder)


def _candidate_dirs(root: Path, max_depth: int = 3) -> List[Path]:
    dirs, frontier = [root], [root]
    for _ in range(max_depth):
        frontier = [c for d in frontier for c in sorted(d.iterdir())
                    if c.is_dir() and not c.name.startswith((".", "__"))]
        dirs.extend(frontier)
    return dirs


def find_model_dir(root: PathLike) -> Path:
    """
    Return the folder that actually contains the model files.

    Handles ZIPs with a wrapper folder, and folders that hold the final model
    plus Trainer `checkpoint-*` folders (the final model is preferred; if it is
    still ambiguous, set WHISPER_MODEL_SUBDIR in config.py).
    """
    root = Path(root).expanduser().resolve()
    setup_hint = (f"Place '{config.MODEL_ZIP_NAME}' in {config.BASE_DIR} and run:\n"
                  f"    python setup_model.py")
    if not root.is_dir():
        raise ModelNotFoundError(f"Model folder not found: {root}\n{setup_hint}")

    if config.WHISPER_MODEL_SUBDIR:
        chosen = (root / config.WHISPER_MODEL_SUBDIR).resolve()
        if not ((chosen / "config.json").is_file() and _has_weights(chosen)):
            raise ModelNotFoundError(
                f"WHISPER_MODEL_SUBDIR = '{config.WHISPER_MODEL_SUBDIR}' (config.py) does not "
                f"point to a folder with config.json and weights: {chosen}"
            )
        return chosen

    dirs = _candidate_dirs(root)
    complete = [d for d in dirs if (d / "config.json").is_file() and _has_weights(d)]

    if root in complete:
        return root
    final = [d for d in complete if not d.name.startswith("checkpoint-")]
    if len(final) == 1:
        return final[0]
    if len(final) > 1 or (not final and len(complete) > 1):
        options = "\n".join(f"    {d.relative_to(root).as_posix()}" for d in (final or complete))
        raise ModelNotFoundError(
            f"Found more than one model in {root}:\n{options}\n"
            f"Set WHISPER_MODEL_SUBDIR in config.py to the one you want to use."
        )
    if len(complete) == 1:
        logger.warning("Only a Trainer checkpoint was found; using %s", complete[0])
        return complete[0]

    adapters = [d for d in dirs if _is_adapter_only(d)]
    if adapters:
        raise ModelNotFoundError(
            f"{adapters[0]} contains only a LoRA/PEFT adapter (adapter_config.json), not full "
            f"model weights. An adapter needs the original openai/whisper-small weights, which "
            f"this module deliberately does not download.\nIn your Kaggle notebook, merge it and "
            f"export the full model:\n"
            f"    model = model.merge_and_unload()\n"
            f"    model.save_pretrained(OUTPUT_DIR); processor.save_pretrained(OUTPUT_DIR)"
        )

    found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*")
                   if p.is_file() and p.name != ".gitkeep")
    listing = "\n    ".join(found[:30]) if found else "(folder is empty)"
    raise ModelNotFoundError(
        f"No Whisper model found in {root}.\n"
        f"Expected 'config.json' plus weights (model.safetensors, pytorch_model.bin or a "
        f"sharded *.index.json).\nFiles currently present:\n    {listing}\n{setup_hint}"
    )


def _check_weights(model_dir: Path) -> None:
    """Catch truncated downloads, Git-LFS pointer stubs and missing shards early."""
    for idx_name in _SHARD_INDEX_FILES:
        idx = model_dir / idx_name
        if idx.is_file():
            try:
                shards = set(json.loads(idx.read_text(encoding="utf-8"))["weight_map"].values())
            except Exception as exc:
                raise ModelNotFoundError(f"Shard index {idx.name} is unreadable: {exc}") from exc
            missing = sorted(s for s in shards if not (model_dir / s).is_file())
            if missing:
                raise ModelNotFoundError(
                    f"Sharded checkpoint is incomplete; missing: {', '.join(missing)}"
                )
            return
    for name in _SINGLE_WEIGHT_FILES:
        f = model_dir / name
        if f.is_file():
            size = f.stat().st_size
            if size < _MIN_WEIGHT_BYTES:
                raise ModelNotFoundError(
                    f"{name} is only {size} bytes. It is an incomplete download or a Git-LFS "
                    f"pointer, not real weights (Whisper Small is ~480-970 MB). Re-download the ZIP."
                )
            return


def validate_model_dir(model_dir: Path) -> dict:
    """Check config, weights and processor files. Returns the parsed config.json."""
    try:
        model_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception as exc:
        raise ModelNotFoundError(f"config.json in {model_dir} is unreadable: {exc}") from exc
    if model_cfg.get("model_type") != "whisper":
        raise ModelNotFoundError(
            f"config.json says model_type='{model_cfg.get('model_type')}', expected 'whisper'. "
            f"Wrong folder? ({model_dir})"
        )

    _check_weights(model_dir)

    missing = []
    if not any((model_dir / n).is_file() for n in _PREPROCESSOR_FILES):
        missing.append(" or ".join(_PREPROCESSOR_FILES))
    if not any(all((model_dir / f).is_file() for f in fset) for fset in _TOKENIZER_FILE_SETS):
        missing.append("tokenizer.json  (or vocab.json + merges.txt)")
    if missing:
        raise ModelNotFoundError(
            f"The model folder {model_dir} has weights but is missing processor files:\n"
            + "".join(f"    - {m}\n" for m in missing)
            + "These are written by `processor.save_pretrained(output_dir)`. If your Kaggle\n"
              "notebook only ran `trainer.save_model()`, add this and re-export the ZIP:\n"
              "    processor.save_pretrained(OUTPUT_DIR)"
        )

    saved_with = model_cfg.get("transformers_version")
    if saved_with:
        try:
            import transformers
            from packaging.version import Version
            if Version(saved_with).major > Version(transformers.__version__).major:
                logger.warning("Model was saved with transformers %s but %s is installed; "
                               "upgrade transformers if loading fails.",
                               saved_with, transformers.__version__)
        except Exception:
            pass
    return model_cfg


# ---------------------------------------------------------------------------
# Audio loading
# ---------------------------------------------------------------------------
def _decode_with_ffmpeg(path: Path, target_sr: int) -> np.ndarray:
    """
    Decode any FFmpeg-readable file to float32 at target_sr, keeping all
    channels so they are averaged exactly like the soundfile path (FFmpeg's
    own -ac 1 downmix uses different gains).
    """
    channels = 1
    if shutil.which("ffprobe"):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
             "stream=channels", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, check=False)
        if probe.returncode != 0 or not probe.stdout.strip():
            raise RuntimeError(probe.stderr.strip() or "no audio stream found")
        channels = max(1, int(probe.stdout.strip().splitlines()[0].strip(",")))
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-vn",
           "-f", "f32le", "-acodec", "pcm_f32le", "-ar", str(target_sr)]
    cmd += ["-ac", str(channels)] if shutil.which("ffprobe") else ["-ac", "1"]
    proc = subprocess.run(cmd + ["-"], capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace").strip() or "ffmpeg failed")
    data = np.frombuffer(proc.stdout, dtype=np.float32)
    data = data[: len(data) - len(data) % channels].reshape(-1, channels)
    return data.mean(axis=1)


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """(samples,), (samples, channels) or (channels, samples) -> mono float32."""
    audio = np.asarray(audio)
    if np.issubdtype(audio.dtype, np.integer):            # raw PCM ints -> [-1, 1]
        audio = audio.astype(np.float32) / float(np.iinfo(audio.dtype).max + 1)
    audio = audio.astype(np.float32, copy=False)
    if audio.ndim == 2:
        channel_axis = 0 if audio.shape[0] < audio.shape[1] else 1
        audio = audio.mean(axis=channel_axis)               # average channels
    elif audio.ndim != 1:
        raise AudioLoadError(f"Unexpected audio array shape {audio.shape}")
    if not np.all(np.isfinite(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
    return audio


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr <= 0:
        raise AudioLoadError(f"Invalid sample rate: {orig_sr}")
    if orig_sr == target_sr:
        return audio
    import librosa
    return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr,
                            res_type="soxr_hq").astype(np.float32, copy=False)


def load_audio(audio_path: PathLike,
               target_sr: int = config.TARGET_SAMPLE_RATE) -> np.ndarray:
    """
    Load an audio file as a mono float32 numpy array at `target_sr` Hz.

    Reads with libsndfile (soundfile) first, falling back to FFmpeg for
    formats libsndfile cannot decode (M4A/AAC/WEBM...). The waveform is not
    normalised or filtered: Whisper's feature extractor expects raw audio.
    """
    path = Path(audio_path).expanduser()
    if not path.exists():
        raise AudioLoadError(f"Audio file not found: {path.resolve()}")
    if not path.is_file():
        raise AudioLoadError(f"Not a file: {path.resolve()}")
    if path.stat().st_size == 0:
        raise AudioLoadError(f"Audio file is empty (0 bytes): {path.name}")

    ext = path.suffix.lower()
    if ext not in config.SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioLoadError(
            f"Unsupported audio format '{ext}' for {path.name}. "
            f"Supported: {', '.join(sorted(config.SUPPORTED_AUDIO_EXTENSIONS))}"
        )

    try:
        import soundfile as sf
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, channels)
        audio = resample(to_mono_float32(data.mean(axis=1)), sr, target_sr)
    except AudioLoadError:
        raise
    except Exception as sf_error:
        if shutil.which("ffmpeg") is None:
            hint = ("" if ext in {".wav", ".flac", ".ogg"} else
                    " Install FFmpeg (https://ffmpeg.org) to read this format, or convert it:\n"
                    "    ffmpeg -i input" + ext + " -ar 16000 -ac 1 output.wav")
            raise AudioLoadError(
                f"Could not read '{path.name}': it may be corrupted or use an unsupported "
                f"codec.{hint}\n  soundfile: {sf_error}"
            ) from sf_error
        try:
            audio = _decode_with_ffmpeg(path, target_sr)
        except Exception as ff_error:
            raise AudioLoadError(
                f"Could not read '{path.name}': it may be corrupted or use an unsupported codec.\n"
                f"  soundfile: {sf_error}\n  ffmpeg:    {ff_error}"
            ) from ff_error

    audio = to_mono_float32(audio)
    if audio.size == 0:
        raise AudioLoadError(f"Audio file contains no samples: {path.name}")
    if len(audio) < config.MIN_AUDIO_SECONDS * target_sr:
        raise AudioLoadError(
            f"Audio is too short ({len(audio) / target_sr:.2f}s) to transcribe: {path.name}"
        )
    return audio


# ---------------------------------------------------------------------------
# Long-audio windowing + transcript stitching
# ---------------------------------------------------------------------------
def make_windows(n_samples: int, sr: int,
                 chunk_s: float = config.CHUNK_LENGTH_SECONDS,
                 overlap_s: float = config.CHUNK_OVERLAP_SECONDS) -> List[Tuple[int, int]]:
    """(start, end) sample indices of overlapping windows covering the audio."""
    chunk, step = int(chunk_s * sr), int((chunk_s - overlap_s) * sr)
    if step <= 0:
        raise ValueError("CHUNK_OVERLAP_SECONDS must be smaller than CHUNK_LENGTH_SECONDS")
    windows, start = [], 0
    while True:
        end = min(start + chunk, n_samples)
        windows.append((start, end))
        if end >= n_samples:
            return windows
        start += step


def _norm_word(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


def stitch_transcripts(texts: Sequence[str], windows: Sequence[Tuple[int, int]],
                       sr: int) -> str:
    """
    Join transcripts of overlapping windows.

    The overlap region is transcribed twice. We find the longest run of
    identical words between the end of the text so far and the start of the
    next window and join there, so a word cut at a window edge is replaced by
    its complete version from the other window. If no reliable match is
    found, each side keeps roughly its half of the overlap, estimated from
    the window's average speaking rate.
    """
    merged: List[str] = []
    prev_rate = 0.0
    for i, (text, (s, e)) in enumerate(zip(texts, windows)):
        words = text.split()
        rate = len(words) / max((e - s) / sr, 1e-6)     # words per second in this window
        if not words:
            continue
        if not merged or i == 0:
            merged, prev_rate = words, rate
            continue
        overlap_s = max((windows[i - 1][1] - s) / sr, 0.0)
        k = min(len(merged), len(words), max(4, int(np.ceil(overlap_s * max(rate, prev_rate) * 1.5)) + 2))
        a = [_norm_word(w) for w in merged[-k:]]
        b = [_norm_word(w) for w in words[:k]]
        m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
        # Join on >= 2 agreeing words, or on one distinctive word (4+ letters).
        if m.size >= 2 or (m.size == 1 and len(a[m.a]) >= 4):
            cut_prev = len(merged) - k + m.a + m.size
            merged = merged[:cut_prev] + words[m.b + m.size:]
        else:
            drop_prev = int(round(prev_rate * overlap_s / 2))
            drop_next = int(round(rate * overlap_s / 2))
            merged = merged[:max(len(merged) - drop_prev, 0)] + words[drop_next:]
        prev_rate = rate
    return " ".join(merged).strip()


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------
@dataclass
class TranscriptionResult:
    text: str
    audio_seconds: float
    inference_seconds: float          # model time only (excludes file decoding)
    num_windows: int
    silent: bool = False              # True if no non-silent audio was found

    @property
    def real_time_factor(self) -> float:
        return self.inference_seconds / self.audio_seconds if self.audio_seconds else 0.0


class WhisperService:
    """
    Loads the fine-tuned Whisper model once and transcribes audio.

    Thread-safe for use inside a web/desktop app: inference calls are
    serialized with a lock (one model, many callers).
    """

    def __init__(self,
                 model_dir: Optional[PathLike] = None,
                 device: str = config.DEVICE,
                 language: str = config.LANGUAGE,
                 task: str = config.TASK,
                 max_new_tokens: Optional[int] = config.MAX_NEW_TOKENS,
                 num_beams: Optional[int] = config.NUM_BEAMS,
                 batch_size: int = config.BATCH_SIZE):
        self.model_dir = find_model_dir(model_dir or config.WHISPER_MODEL_DIR)
        self.model_config = validate_model_dir(self.model_dir)

        self.language = language
        self.task = task
        self.batch_size = max(1, int(batch_size))
        self.sample_rate = config.TARGET_SAMPLE_RATE
        self._lock = threading.Lock()

        try:
            import torch
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch is not installed. See README.md -> 'Install dependencies'."
            ) from exc
        self._torch = torch

        self.device = self._select_device(device)
        self.dtype = (torch.float16
                      if self.device.type == "cuda" and config.USE_FP16_ON_CUDA
                      else torch.float32)

        self.processor, self.model = self._load_model()
        self.generation_notes: List[str] = []
        self._gen_kwargs = self._build_generation_kwargs(max_new_tokens, num_beams)
        logger.info("Whisper model loaded from %s on %s", self.model_dir, self.device)

    # -- setup --------------------------------------------------------------
    def _select_device(self, device: str):
        torch = self._torch
        device = (device or "auto").lower()
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but not available; using CPU instead.")
            return torch.device("cpu")
        try:
            return torch.device(device)
        except RuntimeError as exc:
            raise ModelLoadError(f"Invalid device '{device}'. Use auto, cpu or cuda.") from exc

    def _load_model(self):
        try:
            from transformers import WhisperForConditionalGeneration, WhisperProcessor
        except ImportError as exc:
            raise ModelLoadError(
                "transformers is not installed. Run: pip install -r requirements.txt"
            ) from exc

        try:
            processor = WhisperProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load WhisperProcessor (feature extractor + tokenizer) from "
                f"{self.model_dir}:\n  {exc}"
            ) from exc

        try:
            try:  # transformers >= 4.56 uses `dtype`
                model = WhisperForConditionalGeneration.from_pretrained(
                    str(self.model_dir), local_files_only=True, dtype=self.dtype)
            except TypeError:  # older transformers use `torch_dtype`
                model = WhisperForConditionalGeneration.from_pretrained(
                    str(self.model_dir), local_files_only=True, torch_dtype=self.dtype)
        except Exception as exc:
            msg = str(exc)
            hint = ""
            low = msg.lower()
            if "safetensors" in low or "header" in low or "unpickl" in low:
                hint = "\nThe weight file looks corrupted or incomplete; re-download the ZIP."
            elif "out of memory" in low:
                hint = "\nNot enough memory. Close other programs or use --device cpu."
            raise ModelLoadError(f"Failed to load model weights from {self.model_dir}:\n  {msg}{hint}") from exc

        if len(processor.tokenizer) > model.config.vocab_size:
            raise ModelLoadError(
                f"Tokenizer has {len(processor.tokenizer)} tokens but the model vocabulary is "
                f"{model.config.vocab_size}: the tokenizer files do not belong to this model."
            )
        try:
            model.to(self.device)
        except RuntimeError as exc:
            raise ModelLoadError(f"Could not move model to {self.device}: {exc}") from exc
        model.eval()
        return processor, model

    def _build_generation_kwargs(self, max_new_tokens, num_beams) -> dict:
        """
        Force English transcription and otherwise keep the fine-tuned model's own
        generation_config.json. Nothing is written back to disk.
        """
        tok = self.processor.tokenizer
        gc = self.model.generation_config
        kwargs: dict = {}

        lang_token = f"<|{self.language}|>"
        lang_id = tok.convert_tokens_to_ids(lang_token)
        multilingual = lang_id is not None and lang_id != tok.unk_token_id

        if multilingual:
            # Older exports (e.g. made with transformers < 4.27) lack the language
            # tables generate() needs for `language=`/`task=`. Rebuild just those
            # tables, in memory, from the model's own tokenizer.
            if not getattr(gc, "lang_to_id", None) or lang_token not in gc.lang_to_id:
                gc.lang_to_id = {**(getattr(gc, "lang_to_id", None) or {}), lang_token: lang_id}
                self.generation_notes.append("added missing lang_to_id (in memory)")
            if not getattr(gc, "task_to_id", None):
                gc.task_to_id = {t: tok.convert_tokens_to_ids(f"<|{t}|>")
                                 for t in ("transcribe", "translate")}
                self.generation_notes.append("added missing task_to_id (in memory)")
            if getattr(gc, "no_timestamps_token_id", None) is None:
                gc.no_timestamps_token_id = tok.convert_tokens_to_ids("<|notimestamps|>")
            if getattr(gc, "prev_sot_token_id", None) is None:
                # transformers 4.4x otherwise derives this from suppress_tokens[-2] and
                # crashes when a fine-tuning notebook set suppress_tokens = [].
                gc.prev_sot_token_id = tok.convert_tokens_to_ids("<|startofprev|>")
            gc.is_multilingual = True
            kwargs.update(language=self.language, task=self.task)
        else:
            self.generation_notes.append("English-only vocabulary: no language token forced")

        limit = getattr(self.model.config, "max_target_positions", 448)
        if max_new_tokens:
            kwargs["max_new_tokens"] = min(int(max_new_tokens), limit - 8)
        elif not (getattr(gc, "max_new_tokens", None) or (gc.max_length or 0) >= 100):
            # transformers' library default (max_length=20) would truncate transcripts.
            kwargs["max_new_tokens"] = limit - 8
            self.generation_notes.append(f"max_new_tokens={limit - 8} (config had no usable limit)")
        if num_beams:
            kwargs["num_beams"] = int(num_beams)
        return kwargs

    # -- inference ----------------------------------------------------------
    def _generate_batch(self, pieces: List[np.ndarray]) -> List[str]:
        inputs = self.processor.feature_extractor(
            pieces, sampling_rate=self.sample_rate, return_tensors="pt",
            return_attention_mask=True)
        features = inputs.input_features.to(self.device, dtype=self.dtype)
        mask = inputs.get("attention_mask")
        kwargs = dict(self._gen_kwargs)
        if mask is not None:
            kwargs["attention_mask"] = mask.to(self.device)
        with self._torch.inference_mode():
            ids = self.model.generate(features, **kwargs)
        if not isinstance(ids, self._torch.Tensor):      # some versions return a dict/output
            ids = ids["sequences"] if isinstance(ids, dict) else ids.sequences
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]

    def _run(self, audio: np.ndarray) -> TranscriptionResult:
        duration = len(audio) / self.sample_rate
        windows = make_windows(len(audio), self.sample_rate)
        min_len = int(config.MIN_AUDIO_SECONDS * self.sample_rate)

        texts = [""] * len(windows)
        todo = [i for i, (s, e) in enumerate(windows)
                if e - s >= min_len and float(np.max(np.abs(audio[s:e]))) >= config.SILENCE_PEAK_THRESHOLD]

        start = time.perf_counter()
        with self._lock:
            try:
                for b in range(0, len(todo), self.batch_size):
                    idx = todo[b:b + self.batch_size]
                    for i, t in zip(idx, self._generate_batch([audio[windows[i][0]:windows[i][1]] for i in idx])):
                        texts[i] = t
                if self.device.type == "cuda":
                    self._torch.cuda.synchronize()
            except self._torch.cuda.OutOfMemoryError as exc:
                self._torch.cuda.empty_cache()
                raise TranscriptionError(
                    "GPU ran out of memory. Lower BATCH_SIZE in config.py or use --device cpu."
                ) from exc
            except Exception as exc:
                raise TranscriptionError(f"Model inference failed: {exc}") from exc
        elapsed = time.perf_counter() - start

        text = texts[0] if len(windows) == 1 else stitch_transcripts(texts, windows, self.sample_rate)
        return TranscriptionResult(text=text, audio_seconds=duration, inference_seconds=elapsed,
                                   num_windows=len(windows), silent=not todo)

    def transcribe_detailed(self, audio_path: PathLike) -> TranscriptionResult:
        """Transcribe one file; returns text plus duration/timing information."""
        audio = load_audio(audio_path, self.sample_rate)
        try:
            return self._run(audio)
        except TranscriptionError as exc:
            raise TranscriptionError(f"{Path(audio_path).name}: {exc}") from exc

    def transcribe(self, audio_path: PathLike) -> str:
        """Transcribe one audio file and return clean text ("" if silent)."""
        return self.transcribe_detailed(audio_path).text

    def transcribe_array(self, audio: np.ndarray, sample_rate: int) -> str:
        """Transcribe audio already in memory (e.g. a microphone buffer)."""
        audio = resample(to_mono_float32(audio), int(sample_rate), self.sample_rate)
        if len(audio) < config.MIN_AUDIO_SECONDS * self.sample_rate:
            raise AudioLoadError("Audio is too short to transcribe.")
        return self._run(audio).text

    def warmup(self) -> None:
        """One short dummy pass so the first real timing excludes CUDA/kernel start-up."""
        noise = (np.random.default_rng(0).standard_normal(self.sample_rate) * 0.01).astype(np.float32)
        try:
            self._run(noise)
        except TranscriptionError:
            pass

    @property
    def device_name(self) -> str:
        if self.device.type == "cuda":
            return f"cuda ({self._torch.cuda.get_device_name(self.device)})"
        return "cpu"


# ---------------------------------------------------------------------------
# Shared singleton for the main ALM app
# ---------------------------------------------------------------------------
_service: Optional[WhisperService] = None
_service_lock = threading.Lock()


def get_whisper_service(**kwargs) -> WhisperService:
    """Return one shared WhisperService. kwargs only apply to the first call."""
    global _service
    with _service_lock:
        if _service is None:
            _service = WhisperService(**kwargs)
    return _service
