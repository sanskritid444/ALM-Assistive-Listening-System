"""
Pipeline tests.

1. Fast tests (always run): the real AudioPipeline orchestration, file
   handling, JSON output and CLI with MOCKED model services. They need no
   model, GPU or network and finish in a few seconds.

2. Real-model tests (opt-in, slow). They use sample_audio/test11.wav:
     * Silero VAD only               -> runs when silero-vad is installed
     * ALL five real models          -> only when ALM_RUN_REAL_MODELS=1

Run from the project root (PowerShell):

    python -m unittest tests.test_result_formatter tests.test_pipeline_integration -v
    $env:ALM_RUN_REAL_MODELS = "1"; python -m unittest tests.test_pipeline_integration -v
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import AudioPipeline, PipelineConfig, validate_combined_result  # noqa: E402
from pipeline import adapters as A  # noqa: E402
from pipeline import schemas as S  # noqa: E402
from pipeline.audio_validation import sha256_of_file  # noqa: E402
from pipeline.exceptions import OutputDirectoryError, PipelineConfigError  # noqa: E402

SAMPLE = PROJECT_ROOT / "sample_audio" / "test11.wav"


def setUpModule():
    # Failures are provoked on purpose below; keep their expected ERROR log lines
    # off the console (they are still written to each run's pipeline.log).
    import logging
    logging.getLogger("alm.pipeline").propagate = False


def tearDownModule():
    import logging
    logging.getLogger("alm.pipeline").propagate = True


# ---------------------------------------------------------------------------
# Fake model services (unit tests only - never used by production code)
# ---------------------------------------------------------------------------
class FakeAdapter(A.BaseAdapter):
    def __init__(self, name: str, fail: Exception | None = None):
        super().__init__()
        self.name = name
        self.fail = fail
        self.calls: List[Dict[str, Any]] = []
        self.loads = 0

    def _create(self):
        self.loads += 1
        return object()

    def _maybe_fail(self):
        if self.fail is not None:
            raise self.fail


class FakeDeepFilter(FakeAdapter):
    def run(self, input_path, output_path):
        self.load(); self.calls.append({"path": Path(input_path)}); self._maybe_fail()
        audio, sr = sf.read(str(input_path), always_2d=True)
        out = np.repeat(audio, 48000 // sr, axis=0) * 0.5 if 48000 % sr == 0 else audio
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output_path), out, 48000)
        dur = len(audio) / sr
        return {"input_file": str(input_path), "output_file": str(output_path),
                "original_duration": round(dur, 3), "enhanced_duration": round(len(out) / 48000, 3),
                "original_sample_rate": sr, "enhanced_sample_rate": 48000,
                "model_sample_rate": 48000, "status": "success"}


class FakeVAD(FakeAdapter):
    def run(self, audio_path):
        self.load(); self.calls.append({"path": Path(audio_path)}); self._maybe_fail()
        return {"audio_file": str(audio_path), "sample_rate": 16000, "total_duration": 2.0,
                "speech_segments": [{"segment_id": 1, "start": 0.2, "end": 1.0, "duration": 0.8, "label": "speech"},
                                    {"segment_id": 2, "start": 1.2, "end": 1.9, "duration": 0.7, "label": "speech"}],
                "speech_segment_count": 2}


class FakeWhisper(FakeAdapter):
    def run(self, audio_path):
        self.load(); self.calls.append({"path": Path(audio_path)}); self._maybe_fail()
        return {"text": "book a ticket to chennai", "audio_seconds": 2.0, "inference_seconds": 0.4,
                "num_windows": 1, "silent": False, "real_time_factor": 0.2, "device": "cpu"}


class FakeDiarization(FakeAdapter):
    def run(self, audio_path):
        self.load(); self.calls.append({"path": Path(audio_path)}); self._maybe_fail()
        return [{"speaker": "SPEAKER_00", "start": 0.1, "end": 1.1, "duration": 1.0},
                {"speaker": "SPEAKER_01", "start": 0.9, "end": 1.95, "duration": 1.05}]


class FakeYAMNet(FakeAdapter):
    def run(self, audio_path, top_k):
        self.load(); self.calls.append({"path": Path(audio_path), "top_k": top_k}); self._maybe_fail()
        return {"audio_file": Path(audio_path).name, "duration_seconds": 2.0, "sample_rate": 16000,
                "model": "Google YAMNet", "total_sound_classes": 521, "total_segments": 1,
                "segments": [{"start_seconds": 0.0, "end_seconds": 0.96,
                              "predictions": [{"sound": "Vehicle horn", "confidence": 0.61}],
                              "diagnostic_predictions": [{"sound": "Alarm", "confidence": 0.03}]}]}


def fake_adapters(**fail: Exception) -> Dict[str, FakeAdapter]:
    classes = {S.NOISE_REDUCTION: FakeDeepFilter, S.VAD: FakeVAD, S.TRANSCRIPTION: FakeWhisper,
               S.DIARIZATION: FakeDiarization, S.ENVIRONMENTAL: FakeYAMNet}
    return {stage: cls(stage, fail.get(stage)) for stage, cls in classes.items()}


def write_tone(path: Path, seconds=2.0, sr=16000, channels=2) -> Path:
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t)
    sf.write(str(path), np.stack([x] * channels, axis=1), sr, subtype="PCM_16")
    return path


class PipelineTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        (self.tmp / "input").mkdir()
        self.input = write_tone(self.tmp / "input" / "recording.wav")   # stereo 16 kHz, 2 s
        self.out = self.tmp / "out"

    def tearDown(self):
        self._tmp.cleanup()

    def make(self, adapters=None, **cfg) -> tuple[AudioPipeline, Dict[str, FakeAdapter]]:
        adapters = adapters or fake_adapters()
        return AudioPipeline(PipelineConfig(output_dir=self.out, **cfg), adapters=adapters), adapters

    def load_json(self, path: Path) -> Dict[str, Any]:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def assert_outputs_valid(self, result) -> Dict[str, Any]:
        """Combined + all five module JSONs exist, parse and match the contract."""
        self.assertTrue(result.combined_json_path.is_file())
        on_disk = self.load_json(result.combined_json_path)
        self.assertEqual(on_disk, result.data)
        self.assertEqual(validate_combined_result(on_disk), [])
        for stage, fname in S.MODULE_OUTPUT_FILES.items():
            module = self.load_json(result.run_dir / S.MODULE_OUTPUTS_DIR / fname)
            self.assertEqual(module["stage"], stage)
            self.assertEqual(module["status"], on_disk["processing"][stage]["status"])
        text = result.combined_json_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.tmp), text)               # no absolute paths in public JSON
        self.assertNotIn(self.tmp.as_posix(), text)
        return on_disk


# ---------------------------------------------------------------------------
# Fast tests with mocked models
# ---------------------------------------------------------------------------
class TestSuccessfulRun(PipelineTestCase):
    def test_full_success_and_audio_routing(self):
        pipe, ad = self.make()
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "success")
        self.assertEqual(d["errors"], [])

        enhanced = result.run_dir / "enhanced" / "enhanced_audio.wav"
        self.assertEqual(result.enhanced_audio_path, enhanced)
        self.assertTrue(enhanced.is_file())
        self.assertEqual(d["processing"]["noise_reduction"]["output_file"], "enhanced/enhanced_audio.wav")

        # Speech branch got the ENHANCED file; YAMNet got the ORIGINAL file.
        self.assertEqual(ad[S.NOISE_REDUCTION].calls[0]["path"], self.input)
        self.assertEqual(ad[S.VAD].calls[0]["path"], enhanced)
        self.assertEqual(ad[S.TRANSCRIPTION].calls[0]["path"], enhanced)
        self.assertEqual(ad[S.DIARIZATION].calls[0]["path"], enhanced)
        self.assertEqual(ad[S.ENVIRONMENTAL].calls[0]["path"], self.input)
        self.assertEqual(ad[S.ENVIRONMENTAL].calls[0]["top_k"], 10)
        self.assertEqual(d["processing"]["environmental_sounds"]["source"], "original")
        self.assertEqual(d["audio_sources"]["environmental_source"], "original")

        # Module outputs integrated correctly
        self.assertEqual(d["input"]["channels"], 2)
        self.assertEqual(d["input"]["sample_rate"], 16000)
        self.assertEqual(d["processing"]["transcription"]["text"], "book a ticket to chennai")
        self.assertFalse(d["processing"]["transcription"]["timing_available"])
        self.assertEqual(d["summary"]["speaker_count"], 2)
        self.assertEqual(d["summary"]["speech_segment_count"], 2)
        self.assertEqual(d["summary"]["environmental_segment_count"], 1)
        self.assertEqual(d["processing"]["diarization"]["overlapping_speech_regions"][0]["speakers"],
                         ["SPEAKER_00", "SPEAKER_01"])
        assoc = d["speech_segments_with_speakers"]
        self.assertEqual(assoc["status"], "success")
        self.assertTrue(assoc["approximate"])
        self.assertEqual(len(assoc["segments"]), 2)
        self.assertTrue((result.run_dir / "pipeline.log").is_file())

    def test_original_audio_never_modified(self):
        before = (sha256_of_file(self.input), self.input.stat().st_mtime_ns, self.input.stat().st_size)
        files_before = sorted(p.name for p in self.input.parent.iterdir())
        pipe, _ = self.make()
        result = pipe.run(self.input)
        after = (sha256_of_file(self.input), self.input.stat().st_mtime_ns, self.input.stat().st_size)
        self.assertEqual(before, after)
        self.assertEqual(files_before, sorted(p.name for p in self.input.parent.iterdir()))
        self.assertTrue(result.data["input"]["unchanged_after_processing"])
        self.assertEqual(result.data["input"]["sha256"], before[0])

    def test_diarization_source_original(self):
        pipe, ad = self.make(diarization_source="original")
        d = pipe.run(self.input).data
        self.assertEqual(ad[S.DIARIZATION].calls[0]["path"], self.input)
        self.assertEqual(d["processing"]["diarization"]["source"], "original")
        self.assertEqual(d["processing"]["diarization"]["requested_source"], "original")
        self.assertEqual(ad[S.VAD].calls[0]["path"].name, "enhanced_audio.wav")

    def test_models_loaded_once_and_runs_never_overwrite(self):
        pipe, ad = self.make()
        r1, r2 = pipe.run(self.input), pipe.run(self.input)
        self.assertNotEqual(r1.run_dir, r2.run_dir)
        self.assertTrue(r1.combined_json_path.is_file() and r2.combined_json_path.is_file())
        for adapter in ad.values():
            self.assertEqual(adapter.loads, 1, adapter.name)
            self.assertEqual(len(adapter.calls), 2, adapter.name)

    def test_output_directory_created(self):
        nested = self.tmp / "a" / "b" / "c"
        pipe, _ = self.make()
        result = pipe.run(self.input, output_dir=nested)
        self.assertEqual(result.run_dir.parent, nested.resolve())
        self.assertTrue(result.run_id.startswith("run_"))

    def test_unwritable_output_dir_raises(self):
        blocker = self.tmp / "file_not_dir"
        blocker.write_text("x")
        pipe, _ = self.make()
        with self.assertRaises(OutputDirectoryError):
            pipe.run(self.input, output_dir=blocker / "sub")

    def test_yamnet_threshold_adds_filtered_view(self):
        pipe, _ = self.make(yamnet_threshold=0.5, yamnet_top_k=3)
        d = pipe.run(self.input).data["processing"]["environmental_sounds"]
        self.assertEqual(d["top_k"], 3)
        self.assertEqual(d["filtered"]["segment_count"], 1)
        self.assertEqual(len(d["segments"][0]["diagnostic_predictions"]), 1)   # raw kept


class TestPartialAndFailedRuns(PipelineTestCase):
    def test_whisper_fails_yamnet_preserved(self):
        pipe, _ = self.make(fake_adapters(transcription=RuntimeError("CUDA exploded")))
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "partial_success")
        self.assertEqual(d["processing"]["transcription"]["status"], "failed")
        self.assertIsNone(d["processing"]["transcription"]["text"])
        self.assertFalse(d["summary"]["transcript_available"])
        self.assertEqual(d["processing"]["environmental_sounds"]["status"], "success")
        self.assertEqual(d["summary"]["environmental_segment_count"], 1)
        self.assertEqual(d["errors"], [{"stage": "transcription", "error_type": "RuntimeError",
                                        "message": "CUDA exploded", "fallback": None}])
        module = self.load_json(result.run_dir / "module_outputs" / "transcription.json")
        self.assertEqual(module["status"], "failed")
        self.assertIsNone(module["module_output"])

    def test_noise_reduction_failure_falls_back_to_original(self):
        pipe, ad = self.make(fake_adapters(noise_reduction=OSError("DeepFilterNet missing")))
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "partial_success")
        self.assertIsNone(result.enhanced_audio_path)
        for stage in (S.VAD, S.TRANSCRIPTION, S.DIARIZATION):
            self.assertEqual(ad[stage].calls[0]["path"], self.input)
            self.assertEqual(d["processing"][stage]["status"], "success")
            self.assertEqual(d["processing"][stage]["source"], "original")
        self.assertTrue(d["audio_sources"]["noise_reduction_fallback"])
        self.assertEqual(d["audio_sources"]["speech_stages_source"], "original")
        self.assertEqual(d["errors"][0]["fallback"], "speech stages used the original audio")
        self.assertTrue(any("ORIGINAL" in w for w in d["warnings"]))
        self.assertTrue(any("requested enhanced" in n for n in d["processing"]["diarization"]["notes"]))

    def test_noise_reduction_failure_without_fallback(self):
        pipe, ad = self.make(fake_adapters(noise_reduction=OSError("x")), speech_fallback_to_original=False)
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "partial_success")       # YAMNet still succeeded
        for stage in (S.VAD, S.TRANSCRIPTION, S.DIARIZATION):
            self.assertEqual(ad[stage].calls, [])
            self.assertEqual(d["processing"][stage]["status"], "failed")
        self.assertEqual(d["processing"]["environmental_sounds"]["status"], "success")
        self.assertEqual(len(d["errors"]), 4)

    def test_every_stage_fails_is_failed_never_success(self):
        boom = {s: RuntimeError(f"{s} broke") for s in S.STAGES}
        pipe, _ = self.make(fake_adapters(**boom))
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "failed")
        self.assertEqual(len(d["errors"]), 5)
        self.assertEqual(set(d["summary"]["stage_statuses"].values()), {"failed"})

    def test_secrets_and_paths_removed_from_errors(self):
        msg = f"401 for {self.tmp}/private/x with token hf_ABCDEFGHIJKLMNOPQRSTUV in {Path.home()}"
        pipe, _ = self.make(fake_adapters(diarization=RuntimeError(msg)))
        result = pipe.run(self.input)
        text = result.combined_json_path.read_text(encoding="utf-8")
        self.assertNotIn("hf_ABCDEFGHIJ", text)
        self.assertNotIn(str(Path.home()), text)
        self.assertNotIn(str(self.tmp), text)


class TestInvalidInput(PipelineTestCase):
    def _assert_failed_without_model_calls(self, path, ad):
        pipe, _ = self.make(ad)
        result = pipe.run(path)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "failed")
        self.assertEqual(d["errors"][0]["stage"], "input_validation")
        self.assertEqual(set(d["summary"]["stage_statuses"].values()), {"skipped"})
        for adapter in ad.values():
            self.assertEqual(adapter.calls, [], adapter.name)
        return d

    def test_missing_file(self):
        d = self._assert_failed_without_model_calls(self.tmp / "nope.wav", fake_adapters())
        self.assertIn("not found", d["errors"][0]["message"])

    def test_empty_file(self):
        p = self.tmp / "empty.wav"
        p.write_bytes(b"")
        self._assert_failed_without_model_calls(p, fake_adapters())

    def test_corrupt_file(self):
        p = self.tmp / "corrupt.wav"
        p.write_bytes(b"RIFF\x00\x00not audio" * 30)
        self._assert_failed_without_model_calls(p, fake_adapters())

    def test_unsupported_format(self):
        p = self.tmp / "voice.m4a"
        p.write_bytes(b"\x00" * 64)
        d = self._assert_failed_without_model_calls(p, fake_adapters())
        self.assertIn("Unsupported", d["errors"][0]["message"])


class TestStageDisabling(PipelineTestCase):
    def test_disabled_stages_are_skipped_not_failed(self):
        pipe, ad = self.make(enable_diarization=False, enable_yamnet=False)
        result = pipe.run(self.input)
        d = self.assert_outputs_valid(result)
        self.assertEqual(result.status, "success")
        for stage in (S.DIARIZATION, S.ENVIRONMENTAL):
            self.assertEqual(d["processing"][stage]["status"], "skipped")
            self.assertEqual(ad[stage].calls, [])
            self.assertEqual(ad[stage].loads, 0)                  # model never loaded
        self.assertEqual(d["speech_segments_with_speakers"]["status"], "skipped")
        self.assertIsNone(d["summary"]["speaker_count"])

    def test_noise_reduction_disabled_uses_original_without_fallback_flag(self):
        pipe, ad = self.make(enable_noise_reduction=False)
        d = pipe.run(self.input).data
        self.assertEqual(ad[S.VAD].calls[0]["path"], self.input)
        self.assertFalse(d["audio_sources"]["noise_reduction_fallback"])
        self.assertEqual(d["warnings"], [])
        self.assertEqual(d["status"], "success")

    def test_only_yamnet(self):
        pipe, ad = self.make(enable_noise_reduction=False, enable_vad=False, enable_transcription=False,
                             enable_diarization=False)
        d = pipe.run(self.input).data
        self.assertEqual(d["status"], "success")
        self.assertEqual(ad[S.ENVIRONMENTAL].calls[0]["path"], self.input)

    def test_config_errors(self):
        with self.assertRaises(PipelineConfigError):
            AudioPipeline(diarization_source="denoised", adapters=fake_adapters())
        with self.assertRaises(PipelineConfigError):
            AudioPipeline(enable_noise_reduction=False, enable_vad=False, enable_transcription=False,
                          enable_diarization=False, enable_yamnet=False, adapters=fake_adapters())

    def test_load_models_reports_without_raising(self):
        ad = fake_adapters()
        ad[S.DIARIZATION]._create = mock.Mock(side_effect=RuntimeError("no HF access"))
        pipe = AudioPipeline(PipelineConfig(enable_yamnet=False, output_dir=self.out), adapters=ad)
        report = pipe.load_models()
        self.assertEqual(report[S.ENVIRONMENTAL], "disabled")
        self.assertEqual(report[S.VAD], "loaded")
        self.assertTrue(report[S.DIARIZATION].startswith("error: RuntimeError"))


class TestCLI(PipelineTestCase):
    def run_cli(self, *argv, adapters=None):
        from scripts import run_pipeline as cli
        adapters = adapters or fake_adapters()
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("pipeline.audio_pipeline.default_adapters", return_value=adapters), \
                redirect_stdout(out), redirect_stderr(err):
            code = cli.main(["--input", str(self.input), "--output-dir", str(self.out), "--quiet", *argv])
        return code, out.getvalue(), adapters

    def test_exit_codes(self):
        code, out, _ = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("combined_result.json", out)
        code, _, _ = self.run_cli(adapters=fake_adapters(transcription=RuntimeError("x")))
        self.assertEqual(code, 3)
        code, _, _ = self.run_cli(adapters=fake_adapters(**{s: RuntimeError("x") for s in S.STAGES}))
        self.assertEqual(code, 1)

    def test_flags_mapped(self):
        code, out, ad = self.run_cli("--disable-yamnet", "--disable-vad", "--diarization-source", "original")
        self.assertEqual(code, 0)
        self.assertEqual(ad[S.ENVIRONMENTAL].calls, [])
        self.assertEqual(ad[S.VAD].calls, [])
        self.assertEqual(ad[S.DIARIZATION].calls[0]["path"], self.input)
        path = Path(out.strip().splitlines()[-1].split("Combined JSON: ")[1])
        d = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(d["processing"]["environmental_sounds"]["status"], "skipped")

    def test_missing_input_exit_code(self):
        from scripts import run_pipeline as cli
        with mock.patch("pipeline.audio_pipeline.default_adapters", return_value=fake_adapters()), \
                redirect_stdout(io.StringIO()):
            code = cli.main(["--input", str(self.tmp / "missing.wav"), "--output-dir", str(self.out), "--quiet"])
        self.assertEqual(code, 1)

    def test_bad_config_exit_code(self):
        from scripts import run_pipeline as cli
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--input", str(self.input), "--yamnet-top-k", "0"]), 2)


class TestVADThreadHandling(unittest.TestCase):
    """VADProcessor sets torch threads to 1 globally; the adapter must contain that."""

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch not installed")
    def test_threads_single_during_vad_and_restored_after(self):
        import torch
        seen = {}

        class StubVAD:
            def __init__(self):
                torch.set_num_threads(1)                    # what the real VADProcessor does
                seen["init"] = torch.get_num_threads()

            def detect_speech(self, path):
                seen["run"] = torch.get_num_threads()
                return {"speech_segments": [], "speech_segment_count": 0}

        fake_module = type(sys)("audio_processing.vad_processor")
        fake_module.VADProcessor = StubVAD
        original = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            with mock.patch.dict(sys.modules, {"audio_processing.vad_processor": fake_module}):
                adapter = A.VADAdapter(restore_torch_threads=True)
                adapter.run(Path("x.wav"))
                self.assertEqual(seen, {"init": 1, "run": 1})
                self.assertEqual(torch.get_num_threads(), 2)
        finally:
            torch.set_num_threads(original)


# ---------------------------------------------------------------------------
# Real-model tests (slow / opt-in)
# ---------------------------------------------------------------------------
@unittest.skipUnless(SAMPLE.is_file(), "sample_audio/test11.wav not present")
@unittest.skipUnless(importlib.util.find_spec("silero_vad"), "silero-vad not installed")
class TestRealVAD(unittest.TestCase):
    """Real Silero VAD through the pipeline (other stages disabled)."""

    def test_real_vad_on_test11(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = sha256_of_file(SAMPLE)
            pipe = AudioPipeline(PipelineConfig(enable_noise_reduction=False, enable_transcription=False,
                                                enable_diarization=False, enable_yamnet=False,
                                                output_dir=Path(tmp)))
            result = pipe.run(SAMPLE)
            self.assertEqual(result.status, "success", result.data["errors"])
            self.assertEqual(validate_combined_result(result.data), [])
            vad = result.data["processing"]["vad"]
            self.assertGreater(vad["speech_segment_count"], 0)
            self.assertEqual(vad["source"], "original")
            self.assertEqual(sha256_of_file(SAMPLE), before)


@unittest.skipUnless(os.environ.get("ALM_RUN_REAL_MODELS") == "1",
                     "set ALM_RUN_REAL_MODELS=1 to run all five real models (slow)")
@unittest.skipUnless(SAMPLE.is_file(), "sample_audio/test11.wav not present")
class TestRealFullPipeline(unittest.TestCase):
    """All five real models on test11.wav. Checks structure, not exact values."""

    def test_full_pipeline_on_test11(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = sha256_of_file(SAMPLE)
            result = AudioPipeline(PipelineConfig(output_dir=Path(tmp))).run(SAMPLE)
            d = result.data
            print("\nStatus:", result.status, "| errors:", d["errors"])
            self.assertEqual(validate_combined_result(d), [])
            self.assertEqual(result.status, "success",
                             "a real model failed; see errors above and pipeline.log in the run folder")
            self.assertTrue(result.enhanced_audio_path.is_file())
            self.assertEqual(d["processing"]["noise_reduction"]["enhanced_sample_rate"], 48000)
            self.assertGreater(d["processing"]["vad"]["speech_segment_count"], 0)
            self.assertTrue(d["summary"]["transcript_available"])
            self.assertGreaterEqual(d["summary"]["speaker_count"], 1)
            self.assertEqual(d["processing"]["environmental_sounds"]["source"], "original")
            self.assertEqual(d["processing"]["environmental_sounds"]["total_sound_classes"], 521)
            self.assertEqual(sha256_of_file(SAMPLE), before)
            for fname in S.MODULE_OUTPUT_FILES.values():
                json.loads((result.run_dir / "module_outputs" / fname).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
