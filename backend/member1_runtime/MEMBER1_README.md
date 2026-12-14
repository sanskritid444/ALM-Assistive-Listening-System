# Member 1 – Audio AI & ML: Fine-tuned Whisper (Indian-accented English)

Local inference and WER/CER evaluation for the Whisper Small model fine-tuned
on the AESRC2020 Accented English (Indian) data. Part of the Assistive
Listening and Communication System (ALM).

```
member1_audio_ml/
├── models/
│   ├── __init__.py
│   ├── whisper/              <- extracted fine-tuned model goes here
│   └── whisper_loader.py     <- WhisperService (load once, transcribe many)
├── tests/
│   ├── __init__.py
│   ├── test_whisper.py       <- transcribe one or more recordings
│   └── evaluate_whisper.py   <- WER / CER on a held-out test CSV
├── sample_audio/             <- put your test recordings here
├── evaluation_results/       <- evaluation CSV + JSON are written here
├── setup_model.py            <- extracts + validates the model ZIP
├── config.py                 <- paths, device, audio and decoding settings
└── requirements.txt
```

All commands below are run from inside `member1_audio_ml/`.

## 1. Install dependencies

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate

# NVIDIA GPU: install the CUDA build of PyTorch first (https://pytorch.org/get-started/locally/)
pip install torch --index-url https://download.pytorch.org/whl/cu124
# CPU only: skip the line above

pip install -r requirements.txt
```

Optional: install **FFmpeg** (on PATH) to read `.m4a`, `.aac`, `.webm` or `.mp4` recordings.

## 2. Add the fine-tuned model

1. Download `whisper-small-indian-en.zip` from your Kaggle notebook (Output tab).
2. Put it here: `member1_audio_ml/whisper-small-indian-en.zip`
3. Run:

```bash
python setup_model.py
# or, if the ZIP is elsewhere / named differently:
python setup_model.py "C:/Users/you/Downloads/whisper-small-indian-en.zip"
```

The script extracts into `models/whisper/` via a temporary folder, so a corrupt
ZIP leaves nothing half-written. It flattens a single wrapper folder, never
overwrites existing files, never deletes the ZIP, checks free disk space and
then validates the model.

| Purpose | File(s) |
|---|---|
| Model config | `config.json` (+ `generation_config.json`) |
| Weights | `model.safetensors` or `pytorch_model.bin`, or sharded `*.index.json` + all shards |
| Feature extractor | `preprocessor_config.json` (transformers 4.x) or `processor_config.json` (5.x) |
| Tokenizer | `tokenizer.json`, or `vocab.json` + `merges.txt` (plus the other tokenizer files if present) |

Problems it detects, with a message telling you what to do:

- **Several models in the ZIP** (for example, the final model plus Trainer
  `checkpoint-XXXX` folders). The final model is preferred. If it is still
  ambiguous, set `WHISPER_MODEL_SUBDIR` in `config.py`.
- **LoRA/PEFT adapter only** (`adapter_config.json`). Merge it in Kaggle with
  `model.merge_and_unload()`, then save the full model.
- **Missing processor/tokenizer files.** Add `processor.save_pretrained(OUTPUT_DIR)`
  in Kaggle and export again.
- **Git-LFS pointer, missing shards, or a non-Whisper `config.json`.**

The model is loaded with `local_files_only=True`. There is no fallback to
`openai/whisper-small`.

## 3. How inference works

- **Language.** English transcription is always forced (`<|en|> <|transcribe|>`).
  Everything else (beam count, length limit, suppressed tokens) comes from
  your model's `generation_config.json`, unless you set an override in
  `config.py`. For older exports that lack the language tables newer
  transformers needs, the missing entries are rebuilt in memory from your own
  tokenizer. Files on disk are never changed. Both cases were verified by
  inspecting the decoder prompt on transformers 4.46 and 5.25.
- **Audio.** Audio is decoded with libsndfile, or FFmpeg for M4A/AAC/WEBM.
  Channels are averaged to mono, it is resampled to 16 kHz (soxr high quality)
  and kept as float32. It is **not** normalised, filtered or trimmed: Whisper's
  feature extractor expects raw audio.
- **Long recordings (> 30 s).** These are split into 30 s windows that overlap
  by 6 s. Windows are joined where their transcripts agree inside the overlap,
  so a word cut at one window's edge is taken whole from the neighbouring
  window. Windows are decoded `BATCH_SIZE` at a time to bound GPU memory.
- **Silence.** Windows that are effectively silent (peak below about −70 dBFS)
  are skipped, because Whisper tends to invent text on silence. A fully silent
  file returns an empty transcript.

## 4. Test on your own recordings

Put audio in `sample_audio/`. Formats: `.wav` (recommended), `.flac`, `.ogg`,
`.mp3`, plus `.m4a`/`.aac`/`.webm`/`.mp4` with FFmpeg. Any sample rate, mono or stereo.

```bash
python tests/test_whisper.py                    # every file in sample_audio/
python tests/test_whisper.py clip01.wav         # one file (looked up in sample_audio/)
python tests/test_whisper.py a.wav b.mp3 recs/  # several files and/or folders
python tests/test_whisper.py --cpu              # force CPU (same as --device cpu)
```

The output shows:

- the device and precision, the model load time, and any generation settings filled in
- for each file: duration, transcription time, real-time factor, status and text.

Failures are listed as `FAILED` with the reason. The exit code is non-zero if
the model failed to load or any file failed.

## 5. Evaluate WER and CER (held-out AESRC test set)

Use AESRC recordings that were **not** used for training or validation. Create a CSV:

```csv
audio_path,reference
test/G00473/G00473S1001.wav,I want to book a train ticket to Bangalore
test/G00473/G00473S1002.wav,please speak a little slower
```

`audio_path` may be absolute, or relative to the CSV's folder. Column aliases
are accepted: `path`/`file`/`file_path`, and `text`/`transcript`/`sentence`.

```bash
# Recommended: prove the test set is held out (aborts on any filename overlap)
python tests/evaluate_whisper.py --csv test_set.csv --train-csv train.csv --val-csv val.csv

python tests/evaluate_whisper.py --csv test_set.csv --normalizer whisper  # OpenAI normalizer
python tests/evaluate_whisper.py --csv test_set.csv --limit 20 --cpu      # quick smoke run
python tests/evaluate_whisper.py --csv test_set.csv --strict              # fail if any file fails
```

**Reported:**

- WER and CER, both **corpus-level** (total errors ÷ total reference words or
  characters), which is the standard way to report them
- substitutions, deletions and insertions
- reference word count and number of recordings evaluated
- average inference time per recording, and the real-time factor

Inference time excludes model loading and a warm-up pass, and covers the model
only (not file decoding).

**Normalizers.** The same normalizer is applied to reference and prediction.

- `basic` (default): lowercase, punctuation removed. AESRC transcripts have no
  punctuation, so "Hello, world!" vs "HELLO WORLD" is not counted as an error.
- `whisper`: OpenAI's EnglishTextNormalizer, which also maps "twenty five" to
  "25", standardises spellings and expands contractions. Use it to compare
  with published Whisper results.
- `none`: raw text.

Always state which normalizer you used when you report numbers. It is
recorded in the summary file.

**Checks.** The script aborts on duplicate rows in the test CSV and on any
overlap with the train/val manifests (compared by file name, case-insensitive).
Recordings that cannot be read are listed and excluded, with a prominent
warning and their paths in `failed_files`. `--strict` makes that an error.

**Outputs** in `evaluation_results/`:

- `eval_<timestamp>_per_file.csv`: reference, prediction (raw and normalised),
  per-file WER/CER, duration, inference time, status and error.
- `eval_<timestamp>_summary.json`: all metrics, the failed files, the
  normalizer, generation settings, device, and library versions.

If you stop a run with Ctrl+C, the rows finished so far are saved as
`eval_<timestamp>_PARTIAL_per_file.csv`.

## 6. Using it in the main ALM app

```python
from models.whisper_loader import get_whisper_service, WhisperServiceError

asr = get_whisper_service()          # loads once, shared app-wide (thread-safe)
try:
    text = asr.transcribe("path/to/audio.wav")
    # microphone buffer already in memory (int16 or float, mono or stereo):
    # text = asr.transcribe_array(np_audio, sample_rate=48000)
    # text + timings:
    # result = asr.transcribe_detailed("path/to/audio.wav")
except WhisperServiceError as e:
    show_error_to_user(str(e))
```

Errors are typed: `ModelNotFoundError`, `ModelLoadError`, `AudioLoadError` and
`TranscriptionError`, all subclasses of `WhisperServiceError`.

## Settings (`config.py`)

| Setting | Default | Notes |
|---|---|---|
| `DEVICE` | `"auto"` | CUDA if available, else CPU |
| `USE_FP16_ON_CUDA` | `True` | half precision on GPU |
| `WHISPER_MODEL_SUBDIR` | `None` | choose a folder when several models are present |
| `NUM_BEAMS` / `MAX_NEW_TOKENS` | `None` | `None` = use the model's generation_config |
| `CHUNK_OVERLAP_SECONDS` | `6` | overlap between 30 s windows for long audio |
| `BATCH_SIZE` | `4` | windows per generate() call; lower if the GPU runs out of memory |
| `SILENCE_PEAK_THRESHOLD` | `3e-4` | windows quieter than this are skipped |
| `LANGUAGE` / `TASK` | `"en"` / `"transcribe"` | always forced |
