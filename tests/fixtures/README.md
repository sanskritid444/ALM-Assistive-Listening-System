# Test fixtures

No audio files are stored here on purpose.

* **Fast tests** (`tests/test_result_formatter.py`, `tests/test_pipeline_integration.py`)
  generate small synthetic WAV/FLAC files (sine tones, silence, NaN values,
  empty and corrupt files) in a temporary folder and delete them afterwards.
  The model services are replaced by fakes, so no model is loaded.
* **Real-model tests** read the existing `sample_audio/test11.wav` (read-only;
  its SHA-256 is checked before and after).
  * `TestRealVAD` runs automatically when `silero-vad` is installed.
  * `TestRealFullPipeline` runs all five models and only runs when the
    environment variable `ALM_RUN_REAL_MODELS=1` is set.

If you add fixtures later, keep them small (a few seconds, mono 16 kHz WAV)
and do not commit private recordings.
