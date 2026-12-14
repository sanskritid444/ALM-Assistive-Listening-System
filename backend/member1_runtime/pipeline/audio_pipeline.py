"""
AudioPipeline: runs the five existing Member 1 modules on one recording.

    from pipeline import AudioPipeline

    pipeline = AudioPipeline()                        # models load lazily (or preload=True)
    result = pipeline.run("sample_audio/test11.wav")
    print(result.status, result.combined_json_path)
    data = result.data                                # same content as combined_result.json

Flow (see docs/PIPELINE_ARCHITECTURE.md):

    original ─► validate ─┬─► DeepFilterNet2 ─► enhanced ─┬─► Silero VAD
                          │   (fallback: original)        ├─► Whisper (full file)
                          │                               └─► pyannote (enhanced|original)
                          └─► YAMNet (always ORIGINAL)

The original file is only read, never written. Every run gets its own
folder under results/pipeline/ and earlier runs are never overwritten.
"""

from __future__ import annotations

import dataclasses
import logging
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from . import result_formatter as F
from . import schemas as S
from .adapters import PROJECT_ROOT, BaseAdapter, default_adapters
from .audio_validation import sha256_of_file, validate_audio_file
from .exceptions import InputValidationError, OutputDirectoryError, StageError

logger = logging.getLogger("alm.pipeline")
PathLike = Union[str, Path]

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "pipeline"
DURATION_TOLERANCE_SECONDS = 0.5   # warn if enhanced audio length differs more than this


class AudioPipeline:
    """
    Orchestrates noise reduction, VAD, transcription, diarization and
    environmental-sound detection for one recording at a time.

    Args:
        config:   PipelineConfig. Defaults to all stages enabled.
        preload:  load all enabled models now (recommended for a server, so the
                  first request is not slow). Load failures are logged and
                  reported again by run(); they do not raise here.
        adapters: advanced/testing only. Replacement adapters keyed by stage name.
        **overrides: shortcut for config fields, e.g.
                  AudioPipeline(enable_yamnet=False, diarization_source="original")

    Raises:
        PipelineConfigError for an invalid configuration.
    """

    def __init__(self, config: Optional[S.PipelineConfig] = None, *, preload: bool = False,
                 adapters: Optional[Dict[str, BaseAdapter]] = None, **overrides: Any) -> None:
        config = config or S.PipelineConfig()
        if overrides:
            config = dataclasses.replace(config, **overrides)
        config.validate()
        self.config = config
        self._adapters: Dict[str, BaseAdapter] = default_adapters(
            restore_torch_threads=config.restore_torch_threads_after_vad)
        if adapters:
            self._adapters.update(adapters)
        self._run_lock = threading.Lock()   # models are not shared between concurrent runs
        if preload:
            self.load_models()

    # ------------------------------------------------------------------ models
    def load_models(self) -> Dict[str, str]:
        """
        Load the models of all enabled stages. Returns {stage: "loaded" | "error: ..."}.
        Never raises for a model problem: run() will report it as a failed stage.
        """
        report: Dict[str, str] = {}
        for stage, enabled in self.config.enabled_stages().items():
            if not enabled:
                report[stage] = "disabled"
                continue
            try:
                self._adapters[stage].load()
                report[stage] = "loaded"
            except Exception as exc:  # noqa: BLE001 - reported, not hidden
                logger.error("Could not load model for %s: %s", stage, exc, exc_info=True)
                report[stage] = f"error: {type(exc).__name__}: {F.sanitize_message(exc, project_root=PROJECT_ROOT)}"
        return report

    # --------------------------------------------------------------------- run
    def run(self, audio_path: PathLike, output_dir: Optional[PathLike] = None) -> S.PipelineResult:
        """
        Process one recording.

        Args:
            audio_path: recording to process (.wav, .flac, .ogg, .mp3). Never modified.
            output_dir: parent folder for run folders (default: config.output_dir or
                        <project>/results/pipeline). A new run_<id> folder is created inside.

        Returns:
            PipelineResult (status, run_id, run_dir, combined_json_path,
            enhanced_audio_path, data). Model or audio problems are reported in
            the result, not raised.

        Raises:
            OutputDirectoryError if the run folder cannot be created/written.
        """
        with self._run_lock:
            return self._run(Path(audio_path), output_dir)

    def _run(self, audio_path: Path, output_dir: Optional[PathLike]) -> S.PipelineResult:
        t_start = time.perf_counter()
        created_at = F.utc_now_iso()
        audio_path = audio_path.expanduser()
        if not audio_path.is_absolute():
            audio_path = (Path.cwd() / audio_path)
        run_id, run_dir = self._create_run_dir(output_dir)
        log_handler = self._attach_log_file(run_dir)
        cfg = self.config
        enabled = cfg.enabled_stages()

        stage_results: Dict[str, S.StageResult] = {}
        errors: List[Dict[str, Any]] = []
        warnings: List[str] = []
        timing: Dict[str, Any] = {}
        sources = {"original_file": audio_path.name, "enhanced_file": None,
                   "speech_stages_source": None, "diarization_source": None,
                   "environmental_source": None, "noise_reduction_fallback": False}

        try:
            logger.info("Run %s started for %s", run_id, audio_path.name)

            # 1. Validation --------------------------------------------------
            t0 = time.perf_counter()
            input_meta: Optional[Dict[str, Any]] = None
            try:
                input_meta = validate_audio_file(audio_path)
                warnings += input_meta.pop("warnings", [])
                logger.info("Input: %.3f s, %d Hz, %d channel(s)", input_meta["duration_seconds"],
                            input_meta["sample_rate"], input_meta["channels"])
            except InputValidationError as exc:
                errors.append(self._error_entry("input_validation", exc, run_dir))
                logger.error("Input validation failed: %s", exc)
            timing["input_validation"] = round(time.perf_counter() - t0, 3)

            if input_meta is None:
                for stage in S.STAGES:
                    stage_results[stage] = S.StageResult(
                        stage, S.STAGE_SKIPPED,
                        notes=["not run: input validation failed" if enabled[stage] else "disabled"])
            else:
                self._process(audio_path, run_dir, enabled, stage_results, errors, warnings,
                              timing, sources)
                # Prove the original recording was not modified.
                unchanged = sha256_of_file(audio_path) == input_meta["sha256"]
                input_meta["unchanged_after_processing"] = unchanged
                if not unchanged:
                    msg = "The original recording changed during processing (SHA-256 mismatch)."
                    warnings.append(msg)
                    logger.error(msg)

            timing["total"] = round(time.perf_counter() - t_start, 3)
            combined = F.build_combined_result(
                run_id=run_id, created_at=created_at, config=cfg, input_meta=input_meta,
                input_valid=input_meta is not None, stage_results=stage_results,
                audio_sources=sources, errors=errors, warnings=warnings, timing=timing)

            self._write_outputs(run_dir, stage_results, combined)
            combined_path = run_dir / S.COMBINED_FILE_NAME
            enhanced = run_dir / sources["enhanced_file"] if sources["enhanced_file"] else None
            logger.info("Run %s finished: %s (%.1f s). Combined result: %s",
                        run_id, combined["status"], timing["total"], combined_path)
            return S.PipelineResult(status=combined["status"], run_id=run_id, run_dir=run_dir,
                                    combined_json_path=combined_path, enhanced_audio_path=enhanced,
                                    data=combined)
        finally:
            logger.removeHandler(log_handler)
            logger.setLevel(getattr(log_handler, "previous_level", logging.NOTSET))
            log_handler.close()

    # ------------------------------------------------------------- the stages
    def _process(self, audio_path: Path, run_dir: Path, enabled: Dict[str, bool],
                 results: Dict[str, S.StageResult], errors: List[Dict[str, Any]],
                 warnings: List[str], timing: Dict[str, Any], sources: Dict[str, Any]) -> None:
        cfg = self.config
        orig, enh = S.SOURCE_ORIGINAL, S.SOURCE_ENHANCED

        # 2. Noise reduction (speech branch) ---------------------------------
        enhanced_path: Optional[Path] = None
        if enabled[S.NOISE_REDUCTION]:
            out = run_dir / S.ENHANCED_DIR / S.ENHANCED_FILE_NAME
            res = self._run_stage(S.NOISE_REDUCTION, orig, timing, run_dir, audio_path,
                                  lambda: self._noise_reduction(audio_path, out))
            results[S.NOISE_REDUCTION] = res
            if res.ok:
                enhanced_path = out
                sources["enhanced_file"] = f"{S.ENHANCED_DIR}/{S.ENHANCED_FILE_NAME}"
                d_in, d_out = res.data.get("original_duration"), res.data.get("enhanced_duration")
                if d_in is not None and d_out is not None and abs(float(d_in) - float(d_out)) > DURATION_TOLERANCE_SECONDS:
                    warnings.append(f"Enhanced audio duration ({d_out} s) differs from the original ({d_in} s).")
        else:
            results[S.NOISE_REDUCTION] = S.StageResult(S.NOISE_REDUCTION, S.STAGE_SKIPPED, notes=["disabled"])

        # Which audio the speech stages read.
        speech_path: Optional[Path]
        if enhanced_path is not None:
            speech_path, speech_source = enhanced_path, enh
        elif enabled[S.NOISE_REDUCTION] and not cfg.speech_fallback_to_original:
            speech_path, speech_source = None, None
        else:
            speech_path, speech_source = audio_path, orig
            if enabled[S.NOISE_REDUCTION]:     # it was enabled but failed
                sources["noise_reduction_fallback"] = True
                warnings.append("Noise reduction failed; speech stages used the ORIGINAL audio.")
        sources["speech_stages_source"] = speech_source
        self._record_failure(results[S.NOISE_REDUCTION], errors, fallback=(
            "speech stages used the original audio" if speech_path is not None
            else "speech stages not run (fallback disabled)"))

        def speech_stage(stage: str, fn: Callable[[Path], Dict[str, Any]],
                         path: Optional[Path], source: Optional[str], notes: List[str]) -> None:
            if not enabled[stage]:
                results[stage] = S.StageResult(stage, S.STAGE_SKIPPED, notes=["disabled"])
            elif path is None:
                entry = self._error_entry(stage, StageError(
                    stage, "noise reduction failed and speech_fallback_to_original is False"), run_dir)
                results[stage] = S.StageResult(stage, S.STAGE_FAILED, error={
                    "error_type": entry["error_type"], "message": entry["message"]})
            else:
                res = self._run_stage(stage, source, timing, run_dir, audio_path, lambda: fn(path))
                res.notes.extend(notes)
                results[stage] = res
            self._record_failure(results[stage], errors)

        # 3-4. VAD and Whisper on the speech source --------------------------
        speech_stage(S.VAD, self._vad, speech_path, speech_source, [])
        speech_stage(S.TRANSCRIPTION, self._transcribe, speech_path, speech_source,
                     ["full-recording transcript; no word or segment timestamps"])

        # 5. Diarization on the requested source -----------------------------
        diar_notes: List[str] = []
        if cfg.diarization_source == enh:
            diar_path, diar_source = speech_path, speech_source
            if speech_source == orig:
                diar_notes.append("requested enhanced audio, used original (no enhanced audio available)")
        else:
            diar_path, diar_source = audio_path, orig
        speech_stage(S.DIARIZATION, self._diarize, diar_path, diar_source, diar_notes)
        sources["diarization_source"] = results[S.DIARIZATION].source

        # 6. YAMNet: environment branch, ALWAYS the original recording -------
        if enabled[S.ENVIRONMENTAL]:
            res = self._run_stage(S.ENVIRONMENTAL, orig, timing, run_dir, audio_path,
                                  lambda: self._yamnet(audio_path))
            res.notes.append("experimental: alarm/knock detection is weak at this stage")
            results[S.ENVIRONMENTAL] = res
            sources["environmental_source"] = orig
        else:
            results[S.ENVIRONMENTAL] = S.StageResult(S.ENVIRONMENTAL, S.STAGE_SKIPPED, notes=["disabled"])
        self._record_failure(results[S.ENVIRONMENTAL], errors)

    def _run_stage(self, stage: str, source: Optional[str], timing: Dict[str, Any], run_dir: Path,
                   audio_path: Path, fn: Callable[[], Dict[str, Any]]) -> S.StageResult:
        """Run one stage; any exception becomes a failed StageResult (logged with traceback)."""
        logger.info("Stage %-22s source=%s ...", stage, source)
        t0 = time.perf_counter()
        try:
            data = fn()
            elapsed = time.perf_counter() - t0
            data = F.sanitize_paths(data, run_dir, PROJECT_ROOT, audio_path)
            logger.info("Stage %-22s success (%.2f s)", stage, elapsed)
            res = S.StageResult(stage, S.STAGE_SUCCESS, source=source, elapsed_seconds=elapsed, data=data)
        except Exception as exc:  # noqa: BLE001 - recorded in the result, never swallowed
            elapsed = time.perf_counter() - t0
            logger.error("Stage %s FAILED: %s: %s", stage, type(exc).__name__,
                         F.sanitize_message(exc, run_dir, PROJECT_ROOT).splitlines()[0])
            logger.debug("Traceback for stage %s:\n%s", stage, traceback.format_exc())
            res = S.StageResult(stage, S.STAGE_FAILED, source=source, elapsed_seconds=elapsed,
                                error={"error_type": type(exc).__name__,
                                       "message": F.sanitize_message(exc, run_dir, PROJECT_ROOT)})
        timing[stage] = round(elapsed, 3)
        return res

    # Stage bodies (each calls one adapter, i.e. one existing module) ----------
    def _noise_reduction(self, src: Path, out: Path) -> Dict[str, Any]:
        data = self._adapters[S.NOISE_REDUCTION].run(src, out)
        if not out.is_file() or out.stat().st_size == 0:
            raise StageError(S.NOISE_REDUCTION, "DeepFilterNet reported success but wrote no audio file")
        return data

    def _vad(self, path: Path) -> Dict[str, Any]:
        return self._adapters[S.VAD].run(path)

    def _transcribe(self, path: Path) -> Dict[str, Any]:
        return self._adapters[S.TRANSCRIPTION].run(path)

    def _diarize(self, path: Path) -> Dict[str, Any]:
        return {"segments": self._adapters[S.DIARIZATION].run(path)}

    def _yamnet(self, path: Path) -> Dict[str, Any]:
        return self._adapters[S.ENVIRONMENTAL].run(path, top_k=self.config.yamnet_top_k)

    # ----------------------------------------------------------------- helpers
    def _create_run_dir(self, output_dir: Optional[PathLike]) -> Tuple[str, Path]:
        base = Path(output_dir or self.config.output_dir or DEFAULT_OUTPUT_DIR).expanduser()
        if not base.is_absolute():
            base = Path.cwd() / base
        for _ in range(5):
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"run_{stamp}_{uuid.uuid4().hex[:6]}"
            run_dir = base / run_id
            try:
                run_dir.mkdir(parents=True, exist_ok=False)     # never reuse a folder
                (run_dir / S.MODULE_OUTPUTS_DIR).mkdir()
                return run_id, run_dir.resolve()
            except FileExistsError:
                continue
            except OSError as exc:
                raise OutputDirectoryError(f"Cannot create run folder in {base}: {exc}") from exc
        raise OutputDirectoryError(f"Could not create a unique run folder in {base}")

    @staticmethod
    def _attach_log_file(run_dir: Path) -> logging.Handler:
        handler = logging.FileHandler(run_dir / S.LOG_FILE_NAME, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s"))
        handler.setLevel(logging.DEBUG)       # full tracebacks go to the run's log file
        handler.previous_level = logger.level  # restored when the run ends
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        return handler

    @staticmethod
    def _error_entry(stage: str, exc: BaseException, run_dir: Path) -> Dict[str, Any]:
        """Entry for the top-level `errors` list."""
        return {"stage": stage, "error_type": type(exc).__name__,
                "message": F.sanitize_message(exc, run_dir, PROJECT_ROOT), "fallback": None}

    @staticmethod
    def _record_failure(result: S.StageResult, errors: List[Dict[str, Any]],
                        fallback: Optional[str] = None) -> None:
        """Add a failed stage to the top-level `errors` list (once)."""
        if result.status == S.STAGE_FAILED and not any(e["stage"] == result.stage for e in errors):
            errors.append({"stage": result.stage, **(result.error or {}), "fallback": fallback})

    @staticmethod
    def _write_outputs(run_dir: Path, results: Dict[str, S.StageResult], combined: Dict[str, Any]) -> None:
        try:
            for stage in S.STAGES:
                r = results[stage]
                F.write_json(run_dir / S.MODULE_OUTPUTS_DIR / S.MODULE_OUTPUT_FILES[stage], {
                    "schema_version": S.SCHEMA_VERSION, "run_id": combined["run_id"],
                    "stage": stage, "status": r.status, "source": r.source,
                    "elapsed_seconds": None if r.elapsed_seconds is None else round(r.elapsed_seconds, 3),
                    "error": r.error, "notes": r.notes,
                    "module_output": r.data if r.ok else None,
                })
            F.write_json(run_dir / S.COMBINED_FILE_NAME, combined)
        except OSError as exc:
            raise OutputDirectoryError(f"Could not write results to {run_dir}: {exc}") from exc
