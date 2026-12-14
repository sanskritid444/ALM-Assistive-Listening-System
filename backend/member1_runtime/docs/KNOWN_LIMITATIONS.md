# Known Limitations (pipeline v1.0.0)

These are the current, known limits of Member 1's audio pipeline. They are
reported honestly so that results are not over-interpreted.

## Transcription (Whisper)

1. **No word-level or segment-level timestamps.** The fine-tuned Whisper
   loader returns one text for the whole recording. `timing_available` is
   always `false`. Captions cannot be time-synchronised yet.
2. **Accuracy figures are dataset-specific.** WER 3.97 % (raw) / 3.73 %
   (normalised) on the AESRC Indian-English test set; validation WER 5.08 %;
   11.48 % at 5 dB SNR on a 300-sample noisy subset. Real conversations,
   other accents, far-field microphones or heavy noise may be worse.
3. Long recordings are transcribed in overlapping 30 s windows that are
   stitched by matching words. Rare duplicated or dropped words at window
   joins are possible.

## Speaker diarization (pyannote)

4. **Evaluation covers only two manually annotated recordings** (DER 10.69 %
   one speaker, 13.04 % two speakers). This is not a general accuracy figure.
5. **Over-splitting**: one real speaker can be split into several labels (a
   one-person recording was split into two; `test11.wav` produced four labels
   at one threshold).
6. The DER evaluation used **original** audio. The pipeline's default
   (`diarization_source="enhanced"`) has **not** been evaluated yet; use
   `--diarization-source original` to reproduce the evaluated setup.
7. Speaker labels are per-recording placeholders, not identities.

## Speaker ↔ transcript

8. **Association is approximate.** It links VAD speech segments to pyannote
   speakers by time overlap. It cannot say which words a speaker said,
   because the transcript has no timestamps.

## Environmental sounds (YAMNet)

9. **Experimental.** Horn was detected strongly (≈ 62 %) in the test file;
   alarm (≈ 2.8 %) and knocking (≈ 0.8 %) confidences were weak. Missing an
   alarm is possible; do not use this as a safety-critical alert yet.
10. Scores are raw YAMNet outputs per 0.96 s patch, not calibrated
    probabilities or validated events. No threshold has been tuned.

## Voice activity detection (Silero)

11. Boundaries were checked by ear on `test11.wav` only (provisionally
    accepted). Thresholds are unchanged module defaults.

## Pipeline / engineering

12. **Testing scope.** Fast tests (64) use mocked models. A real-model run in
    the development sandbox was possible for Silero VAD only. DeepFilterNet,
    pyannote and YAMNet could not be downloaded there and the Whisper weights
    were not included. **The full five-model run must be executed on
    Member 1's machine** (`ALM_RUN_REAL_MODELS=1`, see the handover).
13. TensorFlow (YAMNet) and PyTorch (other models) load into one process. This
    combination on Windows has not yet been run through the full pipeline. If
    an OpenMP error such as `OMP: Error #15 ... libiomp5md.dll` appears,
    report it before applying workarounds.
14. Supported input formats are .wav, .flac, .ogg, .mp3 (VAD and YAMNet read
    with soundfile). Convert other formats first.
15. Processing is sequential and CPU-only; **timing optimisation is
    intentionally deferred**. Per-stage times are recorded in `timing`.
16. YAMNet (TF Hub cache) and pyannote (Hugging Face cache) need their model
    caches present; without internet, a cleared cache makes the stage fail.
17. Existing test `tests/test_diarization.py` calls `diarize(..., num_speakers=...)`,
    which the current `DiarizationProcessor.diarize()` no longer accepts. It
    was left unchanged (not part of this task).
18. `tests/evaluate_whisper.py` needs `jiwer`, which is not installed in the
    current environment.

## Deferred future work (not started on purpose)

* Improve YAMNet alarm/knock detection; evaluate on a larger labelled dataset.
* Expand pyannote evaluation (more speakers, noise, overlaps, rooms; enhanced vs original).
* Timestamp-capable transcription and true speaker-to-transcript alignment (only after evaluation).
* Robustness testing with varied real-world recordings.
* Processing-time optimisation and benchmarking.
* Additional accessibility outputs and event-priority / emergency-sound handling (with Member 3).
