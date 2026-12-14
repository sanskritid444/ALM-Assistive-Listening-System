# ALM Audio Pipeline: API Contract (schema 1.0)

This document defines what the pipeline accepts and returns. Field names and
types are stable within schema major version 1. New optional fields may be
added in 1.x; renames or removals require 2.0.

General rules:

* Times are seconds (float) on the original recording's timeline.
* Paths are relative to the run folder (`enhanced/enhanced_audio.wav`), or a
  bare file name for the input. No absolute paths appear in the JSON.
* A value that a stage could not produce is `null`, never `0` or `""`.
* One field always has one type (or `null`).
* `created_at` is ISO-8601 UTC, e.g. `"2026-12-05T18:09:02Z"`.

---

## 1. Python API

```python
from pipeline import AudioPipeline, PipelineConfig

pipeline = AudioPipeline()                       # all stages, lazy model loading
pipeline = AudioPipeline(preload=True)           # load models now (server start-up)
pipeline = AudioPipeline(enable_yamnet=False)    # keyword shortcut for config fields
pipeline = AudioPipeline(PipelineConfig(diarization_source="original"))

result = pipeline.run("sample_audio/test11.wav")                 # -> PipelineResult
result = pipeline.run("in.wav", output_dir="D:/alm_runs")        # custom parent folder
```

### `AudioPipeline(config=None, *, preload=False, adapters=None, **overrides)`

| Argument | Meaning |
|---|---|
| `config` | `PipelineConfig` (below). Default: everything enabled. |
| `preload` | `True` loads all enabled models immediately. Failures are logged, not raised. |
| `adapters` | Testing/advanced only: replacement model adapters. |
| `**overrides` | Any `PipelineConfig` field, e.g. `enable_diarization=False`. |

Raises `PipelineConfigError` for an invalid configuration.

### `PipelineConfig` fields

| Field | Type | Default | Meaning |
|---|---|---|---|
| `enable_noise_reduction` | bool | `True` | DeepFilterNet2 |
| `enable_vad` | bool | `True` | Silero VAD |
| `enable_transcription` | bool | `True` | Whisper |
| `enable_diarization` | bool | `True` | pyannote |
| `enable_yamnet` | bool | `True` | YAMNet |
| `diarization_source` | `"enhanced"` \| `"original"` | `"enhanced"` | audio given to pyannote |
| `speech_fallback_to_original` | bool | `True` | if noise reduction fails, run speech stages on the original |
| `yamnet_top_k` | int ≥ 1 | `10` | classes kept per YAMNet patch |
| `yamnet_threshold` | float 0–1 or `None` | `None` | optional extra filtered view; raw output always kept |
| `association_min_overlap_ratio` | float 0–1 | `0.10` | only for the `multiple_speakers` flag |
| `output_dir` | path or `None` | `<project>/results/pipeline` | parent of run folders |
| `restore_torch_threads_after_vad` | bool | `True` | see PIPELINE_ARCHITECTURE.md §6 |

VAD and pyannote thresholds are **not** exposed: the existing, evaluated
module settings are used.

### Other methods

| Method | Returns |
|---|---|
| `pipeline.load_models()` | `{stage: "loaded" \| "disabled" \| "error: ..."}`. Never raises for model problems. |

### `run(audio_path, output_dir=None) -> PipelineResult`

| Attribute | Type | Meaning |
|---|---|---|
| `status` | str | `"success"`, `"partial_success"` or `"failed"` |
| `ok` | bool | `status == "success"` |
| `run_id` | str | e.g. `run_20261205T180902Z_54df33` |
| `run_dir` | `Path` | absolute run folder (for the caller; not in the JSON) |
| `combined_json_path` | `Path` | absolute path of `combined_result.json` |
| `enhanced_audio_path` | `Path` or `None` | absolute path of the enhanced WAV, if produced |
| `data` | dict | the combined result (identical to the JSON file) |
| `errors` | list | shortcut for `data["errors"]` |

`run()` does **not** raise for bad recordings or model failures; they are
reported in `status`/`errors`. It raises only `OutputDirectoryError` when
results cannot be written.

### Exceptions (`from pipeline import ...`)

`PipelineError` (base) → `PipelineConfigError`, `InputValidationError`
(used internally, reported in the result), `OutputDirectoryError`, `StageError`.

---

## 2. Command line

```powershell
python scripts\run_pipeline.py --input sample_audio\test11.wav [options]
```

| Option | Effect |
|---|---|
| `--input PATH` | recording (required) |
| `--output-dir PATH` | parent folder for run folders |
| `--disable-noise-reduction` / `--disable-vad` / `--disable-transcription` / `--disable-diarization` / `--disable-yamnet` | mark that stage `skipped` |
| `--diarization-source enhanced\|original` | audio for pyannote (default enhanced) |
| `--no-speech-fallback` | do not use original audio when noise reduction fails |
| `--yamnet-top-k N` | default 10 |
| `--yamnet-threshold X` | add a filtered YAMNet view |
| `--quiet` | print only warnings and the JSON path |
| `--print-json` | print the combined JSON at the end |
| `--help` | usage |

Exit codes: `0` success · `3` partial_success · `1` failed · `2` invalid
arguments/configuration · `4` results could not be written. The last line
printed is always `Combined JSON: <path>` when a result was written.

---

## 3. Run folder

```
results/pipeline/run_<UTC yyyymmddThhmmssZ>_<6 hex>/
├── enhanced/enhanced_audio.wav      only if noise reduction succeeded (48 kHz)
├── module_outputs/
│   ├── noise_reduction.json
│   ├── vad.json
│   ├── transcription.json
│   ├── diarization.json
│   └── yamnet.json
├── combined_result.json
└── pipeline.log                     full log incl. tracebacks (local paths; do not publish)
```

Each module file:

```json
{ "schema_version": "1.0", "run_id": "...", "stage": "vad",
  "status": "success", "source": "enhanced", "elapsed_seconds": 1.92,
  "error": null, "notes": [],
  "module_output": { "...": "the module's own return value, unchanged except paths made relative" } }
```

`module_output` is `null` when the stage failed or was skipped. For
diarization it is `{"segments": [...]}` (the module returns a list).

---

## 4. `combined_result.json`

### Top level

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | str | `"1.0"` |
| `pipeline_version` | str | `"1.0.0"` |
| `run_id` | str | run folder name |
| `created_at` | str | ISO-8601 UTC |
| `status` | str | `success` / `partial_success` / `failed` |
| `input` | object | §4.1 (empty `{}` if the file could not be read at all) |
| `config` | object | effective configuration (no paths) |
| `audio_sources` | object | §4.2 |
| `processing` | object | one section per stage, §4.3 |
| `speech_segments_with_speakers` | object | §4.4, approximate |
| `errors` | list | `{stage, error_type, message, fallback}`; `stage` may also be `input_validation` |
| `warnings` | list of str | e.g. silent/quiet/clipped audio, noise-reduction fallback |
| `summary` | object | §4.5 |
| `timing` | object | seconds per stage + `input_validation` + `total` (stages not run are absent) |

**Status rules**: `success` = every enabled stage succeeded; `failed` = input
invalid or every enabled stage failed; `partial_success` = otherwise. Disabled
(`skipped`) stages do not affect the status.

### 4.1 `input`

`file_name`, `extension`, `format`, `subtype`, `duration_seconds` (float),
`sample_rate` (int), `channels` (int), `frames` (int), `file_size_bytes` (int),
`sha256` (str), `peak_amplitude` (float), `rms_dbfs` (float or `null` if
silent), `unchanged_after_processing` (bool).

### 4.2 `audio_sources`

| Field | Values |
|---|---|
| `original_file` | input file name |
| `enhanced_file` | `"enhanced/enhanced_audio.wav"` or `null` |
| `speech_stages_source` | `"enhanced"`, `"original"`, or `null` (not run) |
| `diarization_source` | source pyannote actually used (or `null`) |
| `environmental_source` | `"original"` or `null` (disabled) |
| `noise_reduction_fallback` | `true` if noise reduction failed and speech stages used the original |

### 4.3 `processing.<stage>`

Common envelope in **every** section:

| Field | Type | Meaning |
|---|---|---|
| `status` | str | `success` / `failed` / `skipped` |
| `source` | str or null | `original` / `enhanced`; `null` if not run |
| `elapsed_seconds` | float or null | wall time incl. first-time model loading |
| `error` | object or null | `{error_type, message}` when failed |
| `notes` | list of str | e.g. `"disabled"`, fallback explanations |

**`noise_reduction`**: `output_file`, `original_duration_seconds`,
`enhanced_duration_seconds`, `original_sample_rate`, `enhanced_sample_rate`,
`model_sample_rate`.

**`vad`**: `sample_rate` (16000), `total_duration_seconds`,
`speech_segment_count`, `speech_seconds`, `segments`:
`[{segment_id, start, end, duration, label:"speech"}]` (module output, 3 decimals).

**`transcription`**:

| Field | Type | Meaning |
|---|---|---|
| `text` | str or null | full-recording transcript (`""` if silent) |
| `language` | str | `"en"` |
| `timing_available` | bool | **always `false`**: the Whisper loader returns no timestamps |
| `timing_granularity` | str | `"none"` |
| `audio_seconds`, `inference_seconds`, `real_time_factor` | float | from `TranscriptionResult` |
| `num_windows` | int | overlapping 30 s windows used |
| `silent` | bool | no non-silent audio found |
| `device` | str | e.g. `"cpu"` |

**`diarization`**: `requested_source`, `speaker_count`, `speakers`
(sorted labels), `segment_count`, `segments`:
`[{speaker, start, end, duration}]` (module output, 2 decimals, overlaps kept),
`overlapping_speech_regions`: `[{start, end, duration, speakers}]`.
Speaker labels (`SPEAKER_00`, …) are per-recording; they do not identify people
and are not consistent between recordings.

**`environmental_sounds`** (experimental):

| Field | Meaning |
|---|---|
| `experimental` | always `true` |
| `model`, `total_sound_classes`, `sample_rate`, `duration_seconds` | from the module |
| `patch_seconds`, `hop_seconds` | 0.96 / 0.48 |
| `top_k` | classes kept per patch |
| `segment_count` | number of patches |
| `segments` | **raw module output**: `[{start_seconds, end_seconds, predictions:[{sound, confidence}], diagnostic_predictions:[...]}]` |
| `label_summary` | derived: per label `max_confidence`, `first_seen_seconds`, `patches_in_top_k`, sorted by confidence |
| `filtered` | `null`, or `{threshold, segment_count, segments}` when `yamnet_threshold` is set |

Confidence values are YAMNet scores (0–1), not calibrated probabilities.

### 4.4 `speech_segments_with_speakers` (approximate)

```json
{ "approximate": true, "status": "success", "reason": null,
  "method": "...", "min_overlap_ratio_for_multiple_speakers": 0.1,
  "segments": [
    { "segment_id": 1, "start": 0.2, "end": 1.0, "duration": 0.8,
      "speakers": [ {"speaker": "SPEAKER_00", "overlap_seconds": 0.8, "overlap_ratio": 1.0},
                    {"speaker": "SPEAKER_01", "overlap_seconds": 0.1, "overlap_ratio": 0.125} ],
      "primary_speaker": "SPEAKER_00", "assignment": "assigned", "multiple_speakers": true } ] }
```

`status` is `skipped` (with `reason`) unless both VAD and diarization succeeded.
It associates **VAD speech segments** with speakers. It does not split the
transcript or attribute words to speakers.

### 4.5 `summary`

| Field | Type | Meaning |
|---|---|---|
| `transcript_available` | bool | transcription succeeded and text is non-empty |
| `speaker_count` | int or null | distinct pyannote labels (`null` if diarization did not succeed) |
| `speech_segment_count` | int or null | VAD segments |
| `environmental_segment_count` | int or null | YAMNet patches (not "events") |
| `top_environmental_sounds` | list or null | up to 5 `{sound, max_confidence}` from `label_summary` |
| `stage_statuses` | object | `{stage: status}` |

### 4.6 Validation helper

```python
from pipeline import validate_combined_result
problems = validate_combined_result(result.data)   # [] means valid for schema 1.0
```

---

## 5. Module interfaces (what each stage receives and returns)

| Stage | Receives | Expects / produces | On failure |
|---|---|---|---|
| noise_reduction | original path + output path | any rate in, 48 kHz WAV out | speech stages fall back to original |
| vad | speech-source path | resamples to 16 kHz mono; returns segments in s | stage failed; association skipped |
| transcription | speech-source path | resamples to 16 kHz mono; returns text, no timestamps | stage failed; other stages unaffected |
| diarization | path per `diarization_source` | pyannote resamples internally; returns turns in s | stage failed; association skipped |
| environmental_sounds | **original** path, `top_k` | resamples to 16 kHz mono; 0.96 s patches | stage failed; speech stages unaffected |
