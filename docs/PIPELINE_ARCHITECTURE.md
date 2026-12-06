# ALM Audio Pipeline: Architecture

Member 1 (Audio AI & ML). Pipeline version 1.0.0, output schema 1.0.

## 1. Purpose

One call takes a recording and coordinates the five existing models:

| Stage | Existing module (unchanged) | Model |
|---|---|---|
| Noise reduction | `noise_reduction/deepfilter_processor.py` → `DeepFilterProcessor.reduce_noise()` | DeepFilterNet2 |
| Voice activity detection | `audio_processing/vad_processor.py` → `VADProcessor.detect_speech()` | Silero VAD |
| Transcription | `models/whisper_loader.py` → `get_whisper_service().transcribe_detailed()` | Fine-tuned Whisper Small (Indian English), local |
| Speaker diarization | `audio_processing/diarization_processor.py` → `DiarizationProcessor.diarize()` | pyannote/speaker-diarization-3.1 |
| Environmental sounds | `yamnet/yamnet_processor.py` → `detect_environmental_sounds()` | Google YAMNet (521 classes) |

The pipeline does **not** reimplement any of these. It calls them through thin
adapters (`pipeline/adapters.py`).

## 2. Data flow

```mermaid
flowchart TD
    IN[Original recording<br/>read-only] --> VAL[Validation + metadata<br/>SHA-256, rate, channels, duration]
    VAL --> NR[DeepFilterNet2<br/>noise reduction]
    VAL --> YAM[YAMNet<br/>ORIGINAL audio]
    NR -->|enhanced_audio.wav, 48 kHz| ENH[Enhanced audio]
    NR -. fails .->|fallback, recorded| ORIGSPEECH[Original audio]
    ENH --> VAD[Silero VAD]
    ENH --> ASR[Whisper<br/>full recording]
    ENH --> DIA[pyannote<br/>default: enhanced]
    ORIGSPEECH -.-> VAD & ASR & DIA
    VAD --> ASSOC[Approximate speaker<br/>association per VAD segment]
    DIA --> ASSOC
    VAD & ASR & DIA & YAM & ASSOC --> OUT[combined_result.json<br/>+ module_outputs/*.json]
```

Text version:

```
original ──► validate ──┬──► DeepFilterNet2 ──► enhanced (48 kHz) ──┬──► Silero VAD ─────┐
                        │        └─ on failure: speech stages use    ├──► Whisper ─────────┤
                        │           the ORIGINAL audio (recorded)    └──► pyannote ────────┤──► combine ──► JSON
                        └──► YAMNet on the ORIGINAL audio ─────────────────────────────────┘
```

### Why two branches?

* **Speech branch (enhanced audio).** DeepFilterNet2 removes background noise,
  which helps VAD, Whisper and (possibly) pyannote.
* **Environment branch (original audio).** Noise reduction is designed to
  suppress exactly the sounds YAMNet must detect (horns, alarms, knocks). YAMNet
  therefore always reads the original recording. This is enforced in code and
  checked by a test.

### Which audio pyannote receives

`diarization_source` is `"enhanced"` by default, following the project
architecture. The existing DER evaluation (10.69 % / 13.04 %) was measured on
**original** audio, so diarization on enhanced audio is not yet evaluated.
Use `diarization_source="original"` (CLI: `--diarization-source original`) to
reproduce the evaluated setup. Comparing both on annotated recordings is a
planned next step (see KNOWN_LIMITATIONS.md).

## 3. Processing order

1. **Validation** (`pipeline/audio_validation.py`): exists, supported
   extension (.wav .flac .ogg .mp3), non-empty, readable, finite sample values,
   at least 0.1 s. Records format, sample rate, channels, frames, duration,
   peak, RMS dBFS and SHA-256. Invalid input → status `failed`, no model runs.
2. **Noise reduction** → `run_dir/enhanced/enhanced_audio.wav`.
3. **VAD** on the speech source.
4. **Whisper** on the speech source (whole recording).
5. **pyannote** on the selected source.
6. **YAMNet** on the original recording.
7. **Integrity check**: the original's SHA-256 is recomputed
   (`input.unchanged_after_processing`).
8. **Combine and save**: module JSONs, `combined_result.json`, `pipeline.log`.

Stages run one after another in one process. No parallelism and no speed
optimisation have been added; timing work is deferred.

## 4. Sample-rate handling

No intermediate resampled files are written. Every module already resamples
internally:

| Stage | Reads | Internal processing rate | Produces |
|---|---|---|---|
| DeepFilterNet2 | original, any rate (torchaudio) | 48 kHz | 48 kHz WAV, same channel count, same duration |
| Silero VAD | speech source (soundfile) | mono 16 kHz (`resample_poly`) | times in seconds |
| Whisper | speech source (soundfile/FFmpeg) | mono 16 kHz (soxr) | text, no timestamps |
| pyannote | selected source | 16 kHz mono (pyannote internal) | times in seconds (2 decimals) |
| YAMNet | original (soundfile) | mono 16 kHz (`resample_poly`) | 0.96 s patches, 0.48 s hop |

DeepFilterNet keeps the duration (checked: a warning is added if enhanced and
original differ by more than 0.5 s), so all time values share one timeline,
whichever audio a stage read.

## 5. How the results are combined without inventing timestamps

* **Transcript**: one text for the whole recording. `timing_available` is
  always `false` and `timing_granularity` is `"none"`. No VAD or speaker times
  are attached to words or sentences.
* **VAD segments** and **diarization turns** are kept separately and unchanged.
* **`speech_segments_with_speakers`** (approximate): for each VAD segment, the
  overlap in seconds with each speaker's merged pyannote turns, and the ratio
  overlap ÷ segment duration. All overlapping speakers are listed (overlapping
  speech is preserved), the largest is `primary_speaker`, a segment with no
  overlap is `unassigned`, and `multiple_speakers` is true when at least two
  speakers each cover ≥ 10 % (configurable). This is a segment-level estimate,
  not a word-to-speaker alignment.
* **`overlapping_speech_regions`**: times where pyannote reports two or more
  speakers at once.

## 6. Model loading lifecycle

* `AudioPipeline()` loads nothing by default. Each model loads the first time
  its stage runs and is then reused for every later `run()` (one instance per
  adapter; Whisper uses its existing singleton, YAMNet its existing
  `lru_cache`).
* `AudioPipeline(preload=True)` or `pipeline.load_models()` loads all enabled
  models up front (recommended for a backend service). Load failures are
  reported, not raised.
* Disabled stages never import their libraries (TensorFlow is imported only if
  YAMNet is enabled; pyannote only if diarization is enabled).
* `run()` holds a lock, so concurrent calls on one pipeline object are
  processed one at a time.
* **Torch threads**: `VADProcessor()` calls `torch.set_num_threads(1)` for the
  whole process. The VAD adapter runs VAD with 1 thread (as tested) and then
  restores the previous thread count, so Whisper, pyannote and DeepFilterNet
  are not slowed down. The VAD module itself is unchanged.
* No `close()` method: none of the underlying modules holds resources that
  need explicit release. Delete the pipeline object to free memory.

## 7. Error handling

| Situation | Result |
|---|---|
| Input missing / unsupported / empty / corrupt / NaN | status `failed`, `errors[0].stage = "input_validation"`, all stages `skipped`, JSON still written |
| A stage raises (any exception) | that stage `failed` with `error_type` + cleaned message; other independent stages still run |
| DeepFilterNet fails | speech stages run on the original audio; `audio_sources.noise_reduction_fallback = true`; warning added; status `partial_success` |
| DeepFilterNet fails and `speech_fallback_to_original=False` | VAD/Whisper/pyannote `failed` (not run); YAMNet still runs |
| Stage disabled | `skipped` (never `failed`), model not loaded |
| Every enabled stage failed | status `failed` |
| Output folder not writable | `OutputDirectoryError` raised (nothing can be saved) |
| Invalid configuration | `PipelineConfigError` raised at construction |

Errors are never hidden: every failed stage has an `error` object and an
entry in the top-level `errors` list. The full traceback is written to the
run's `pipeline.log`. Messages in the JSON are cleaned: project, run and home
paths are replaced by `<project>`, `<run_dir>`, `~`; any other absolute path
is shortened to `<path>/<file name>`; strings that look like Hugging Face
tokens, bearer tokens or `token=`/`password=` values are replaced by `***`.

## 8. Code map

```
pipeline/
├── __init__.py          public API: AudioPipeline, PipelineConfig, PipelineResult, ...
├── audio_pipeline.py    orchestration, run folders, fallback, error capture
├── adapters.py          one adapter per existing module (lazy load, call unchanged)
├── audio_validation.py  input validation + metadata + SHA-256
├── result_formatter.py  pure functions: sections, association, status, JSON writing
├── schemas.py           constants, PipelineConfig, StageResult, PipelineResult, validator
└── exceptions.py        PipelineConfigError, InputValidationError, OutputDirectoryError, StageError
scripts/run_pipeline.py  command-line entry point
```

## 9. Extension points (future stages, not implemented now)

* **New or improved stage**: add an adapter with `load()` + `run()` and a
  formatter section; the envelope (`status`, `source`, `error`, `notes`) stays
  the same.
* **Timestamped transcription**: if a timestamp-capable method is selected and
  evaluated later, fill `segments` in the transcription section and set
  `timing_available: true` / `timing_granularity: "segment"|"word"` (a schema
  minor version bump). The association logic can then use real transcript times.
* **Event priority / emergency sounds**: build on `environmental_sounds.segments`
  and `label_summary` in a separate stage so the raw YAMNet output stays intact.
* **Speed**: the `timing` block already records per-stage seconds for benchmarking.
