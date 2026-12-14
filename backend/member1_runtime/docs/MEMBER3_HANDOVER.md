# Handover to Member 3: Using the Member 1 Audio Pipeline

You need **one import, one method and one result object**. You do not need to
import Whisper, VAD, pyannote, DeepFilterNet or YAMNet yourself.

## 1. Quick start

```python
import sys
sys.path.insert(0, r"D:\member1\member1_audio_ml")   # project root (if your code lives elsewhere)

from pipeline import AudioPipeline

pipeline = AudioPipeline(preload=True)   # create ONCE at backend start-up; loads all models
result = pipeline.run(r"D:\uploads\recording.wav")

if result.status == "failed":
    ...                                   # nothing usable: see result.errors
else:                                     # "success" or "partial_success"
    data = result.data                    # dict, same as combined_result.json
    transcript = data["processing"]["transcription"]["text"]          # may be None
    speakers   = data["processing"]["diarization"]["segments"]        # may be None
    sounds     = data["processing"]["environmental_sounds"]["segments"]  # may be None
```

* **Create the pipeline once** and reuse it. Models load once (tens of seconds)
  and stay in memory. Creating a new `AudioPipeline` per request reloads them.
* `run()` is **synchronous and blocking** and runs on CPU. The full pipeline
  has not been benchmarked yet; Member 1's earlier single-module tests on the
  36.5 s `test11.wav` took 34 s (pyannote) and 6.4 s (DeepFilterNet), so
  expect processing time of the same order as the recording length or more.
  In a web backend, call it from a worker thread or task queue, not the
  request thread. Per-stage times are in `result.data["timing"]`.
* One `AudioPipeline` processes one recording at a time (internal lock).

## 2. What to pass

| Argument | Value |
|---|---|
| `audio_path` | path to a `.wav`, `.flac`, `.ogg` or `.mp3` file (str or `Path`). Any sample rate, mono or stereo. The file is never modified. |
| `output_dir` (optional) | parent folder for results. Default `results\pipeline` inside the project. |

Convert other formats (m4a, webm from browsers, …) to WAV first, e.g.
`ffmpeg -i in.webm -ac 1 -ar 16000 out.wav`. Unsupported formats return
status `failed` with a clear message.

## 3. What you get back

`result` is a `PipelineResult`:

| Attribute | Use |
|---|---|
| `result.status` | `"success"`, `"partial_success"`, `"failed"` |
| `result.data` | full result dict (schema in `docs/API_CONTRACT.md`) |
| `result.combined_json_path` | absolute path of `combined_result.json` |
| `result.enhanced_audio_path` | absolute path of the noise-reduced WAV (48 kHz), or `None` |
| `result.run_dir` / `result.run_id` | the run folder / its name |
| `result.errors` | list of `{stage, error_type, message, fallback}` |

Files written per run (never overwritten):

```
results\pipeline\run_<UTC time>_<id>\
    combined_result.json          <- read this
    enhanced\enhanced_audio.wav   <- noise-reduced audio (if noise reduction succeeded)
    module_outputs\*.json         <- raw per-model outputs (debugging/auditing)
    pipeline.log                  <- full log with tracebacks (contains local paths: keep internal)
```

## 4. Handling status and partial results

Always check each stage's own status before using its fields: a field is
`null` when its stage did not succeed.

```python
d = result.data
stages = d["summary"]["stage_statuses"]          # e.g. {"transcription": "failed", ...}

if stages["transcription"] == "success":
    show_caption(d["processing"]["transcription"]["text"])
elif stages["transcription"] == "failed":
    show_notice("Speech-to-text unavailable for this recording")

if stages["environmental_sounds"] == "success":
    for seg in d["processing"]["environmental_sounds"]["segments"]:
        ...   # seg["start_seconds"], seg["end_seconds"], seg["predictions"]

if d["audio_sources"]["noise_reduction_fallback"]:
    log("noise reduction failed; speech results come from the original audio")
```

| Overall status | Meaning | Suggested backend action |
|---|---|---|
| `success` | every enabled stage worked | use everything |
| `partial_success` | some stages failed, others have results | use the stages with `"success"`, show what is missing |
| `failed` | invalid recording or every stage failed | show `errors[0]["message"]`; do not retry with the same file |

`skipped` means the stage was disabled on purpose; it is not an error.

## 5. Which fields are reliable, approximate or experimental

| Data | Reliability |
|---|---|
| `input.*` metadata, file paths, statuses, errors | exact |
| `transcription.text` | model output; fine-tuned WER 3.97 % (raw) on the AESRC Indian-English test set. **Dataset-specific**, not a real-world guarantee; noisy audio is worse (11.48 % at 5 dB SNR in tests) |
| `transcription.timing_available` | always `false`: there are **no** word or sentence timestamps |
| `vad.segments` | model output; boundaries checked by ear on test11.wav only |
| `diarization.segments` / `speaker_count` | **provisional**: DER 10.7–13.0 % on only two annotated recordings; may split one person into several speakers (test11.wav gave 4 labels) |
| `speech_segments_with_speakers` | **approximate** (time-overlap estimate per VAD segment); never word-level |
| `environmental_sounds.*` | **experimental**: horn detected well in tests; alarm/knock confidence was weak |
| `label_summary`, `filtered`, `top_environmental_sounds` | derived from raw YAMNet scores, not validated detections |

Do not present speaker labels as identities (`SPEAKER_00` is not a name and
changes between recordings), and do not show YAMNet results as guaranteed
alarm detection.

## 6. Turning stages on or off

```python
AudioPipeline(enable_diarization=False)                 # skip pyannote
AudioPipeline(enable_yamnet=False, enable_vad=False)
AudioPipeline(diarization_source="original")            # pyannote on the original audio
AudioPipeline(yamnet_threshold=0.3)                      # add a filtered YAMNet view
```

Or from the command line: `--disable-noise-reduction`, `--disable-vad`,
`--disable-transcription`, `--disable-diarization`, `--disable-yamnet`,
`--diarization-source original`.

## 7. Command-line use (e.g. for a subprocess call)

```powershell
cd D:\member1\member1_audio_ml
.\venv\Scripts\Activate.ps1
python scripts\run_pipeline.py --input sample_audio\test11.wav --quiet
```

The last line printed is `Combined JSON: <path>`. Exit codes: 0 success,
3 partial_success, 1 failed, 2 bad arguments, 4 output folder problem.

## 8. Environment requirements

Use Member 1's existing virtual environment (Python 3.11.9) or an identical one:

* PyTorch 2.8.0 CPU, TorchAudio 2.8.0 CPU, NumPy 1.26.4
* TensorFlow 2.15.1, TensorFlow Hub 0.15.0 (YAMNet)
* DeepFilterNet 0.5.6, silero-vad 6.3, pyannote.audio 3.4.0, transformers 5.26.0
* soundfile, scipy, librosa, soxr (already installed)
* The full list is in `pip_freeze.txt`. The pipeline adds **no new packages**.

Models that must already be present on the machine:

| Model | Where it comes from |
|---|---|
| Fine-tuned Whisper | `models\whisper\` including `model.safetensors` (local only, never downloaded) |
| DeepFilterNet2 | DeepFilterNet's cache (downloaded on first use) |
| Silero VAD | bundled inside the `silero-vad` package |
| pyannote 3.1 | Hugging Face cache; the account must have accepted the model terms and be logged in (`huggingface-cli login`). No token is stored in the code. |
| YAMNet | TF Hub cache (downloaded on first use). Set `TFHUB_CACHE_DIR` to a permanent folder, otherwise Windows may clean the default temp cache. |

For a machine without internet, run the pipeline once while online so all
caches are filled, then keep those cache folders.

## 9. Contact points in the code

* Public API: `pipeline/__init__.py`
* Output contract: `docs/API_CONTRACT.md`, validator `pipeline.validate_combined_result()`
* Limitations: `docs/KNOWN_LIMITATIONS.md`
