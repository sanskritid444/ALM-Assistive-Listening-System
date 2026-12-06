"""
Central configuration for Member 1 - Audio AI & ML (ALM project).

All paths are resolved relative to this file, so the scripts work no matter
which directory you run them from.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent              # .../member1_audio_ml
PROJECT_ROOT = BASE_DIR.parent                          # .../ALM-PROJECT

MODELS_DIR = BASE_DIR / "models"
WHISPER_MODEL_DIR = MODELS_DIR / "whisper"              # extracted fine-tuned model lives here
SAMPLE_AUDIO_DIR = BASE_DIR / "sample_audio"
EVALUATION_RESULTS_DIR = BASE_DIR / "evaluation_results"

# Expected name of the ZIP exported from Kaggle
MODEL_ZIP_NAME = "whisper-small-indian-en.zip"

# If models/whisper/ contains more than one model folder (e.g. the final model
# plus Trainer "checkpoint-XXXX" folders), name the one to use, relative to
# models/whisper/. Example: "checkpoint-4000". None = choose automatically
# (stops with a list of choices if it is ambiguous).
WHISPER_MODEL_SUBDIR = None

# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
TARGET_SAMPLE_RATE = 16_000          # Whisper requires 16 kHz mono audio
MIN_AUDIO_SECONDS = 0.1              # shorter clips are rejected as unusable

# Long recordings (> 30 s) are split into overlapping 30 s windows; the
# transcripts are stitched where the overlap agrees, so words cut at a
# window edge are taken from the neighbouring window instead.
CHUNK_LENGTH_SECONDS = 30            # Whisper's fixed input window (do not raise)
CHUNK_OVERLAP_SECONDS = 6            # overlap between consecutive windows
BATCH_SIZE = 1                      # windows decoded per generate() call (lower if GPU OOM)

# Windows whose peak level is below this (about -70 dBFS) are treated as
# silence and skipped, because Whisper tends to invent text on silence.
SILENCE_PEAK_THRESHOLD = 3e-4

# Extensions accepted by the loader. WAV/FLAC/OGG/MP3 are read by libsndfile
# (bundled with the `soundfile` wheel); M4A/AAC/WEBM/MP4 need FFmpeg on PATH.
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".webm", ".mp4"}

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
LANGUAGE = "en"                      # model was fine-tuned on English (Indian accent)
TASK = "transcribe"
# None = use the values saved in your model's generation_config.json (recommended,
# so inference matches the fine-tuned model). Set a number only to override.
MAX_NEW_TOKENS = None                # per 30 s window; Whisper's hard limit is 448 incl. prompt
NUM_BEAMS = None                     # e.g. 5 for beam search (slower, often slightly lower WER)
USE_FP16_ON_CUDA = True              # half precision on GPU: faster, ~same accuracy

# "auto" picks CUDA when available, else CPU. You can force "cpu" or "cuda".
DEVICE = "auto"
