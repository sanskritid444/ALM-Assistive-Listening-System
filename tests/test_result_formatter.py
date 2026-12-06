"""
Fast unit tests: result formatting, schema, status rules, audio validation.

No models are loaded. Run from the project root:

    python -m unittest tests.test_result_formatter -v
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import result_formatter as F  # noqa: E402
from pipeline import schemas as S  # noqa: E402
from pipeline.audio_validation import sha256_of_file, validate_audio_file  # noqa: E402
from pipeline.exceptions import InputValidationError, PipelineConfigError  # noqa: E402


def write_tone(path: Path, seconds=1.0, sr=16000, channels=1, amp=0.3, subtype="PCM_16"):
    t = np.arange(int(seconds * sr)) / sr
    x = amp * np.sin(2 * np.pi * 220 * t)
    data = np.stack([x] * channels, axis=1) if channels > 1 else x
    sf.write(str(path), data, sr, subtype=subtype)
    return path


def stage(name, status, data=None, source="enhanced", error=None):
    if status == S.STAGE_FAILED and error is None:
        error = {"error_type": "RuntimeError", "message": "boom"}
    if status == S.STAGE_SKIPPED:
        source = None
    return S.StageResult(name, status, source=source, elapsed_seconds=0.1 if status != "skipped" else None,
                         data=data or {}, error=error)


VAD_DATA = {"audio_file": "x.wav", "sample_rate": 16000, "total_duration": 10.0, "speech_segment_count": 2,
            "speech_segments": [
                {"segment_id": 1, "start": 0.5, "end": 2.5, "duration": 2.0, "label": "speech"},
                {"segment_id": 2, "start": 5.0, "end": 6.0, "duration": 1.0, "label": "speech"}]}
DIAR_DATA = {"segments": [
    {"speaker": "SPEAKER_00", "start": 0.4, "end": 2.0, "duration": 1.6},
    {"speaker": "SPEAKER_01", "start": 1.5, "end": 3.0, "duration": 1.5}]}
YAM_DATA = {"audio_file": "x.wav", "duration_seconds": 1.44, "sample_rate": 16000, "model": "Google YAMNet",
            "total_sound_classes": 521, "total_segments": 2, "segments": [
                {"start_seconds": 0.0, "end_seconds": 0.96,
                 "predictions": [{"sound": "Speech", "confidence": 0.9}, {"sound": "Vehicle horn", "confidence": 0.2}],
                 "diagnostic_predictions": [{"sound": "Alarm", "confidence": 0.01}]},
                {"start_seconds": 0.48, "end_seconds": 1.44,
                 "predictions": [{"sound": "Vehicle horn", "confidence": 0.62}, {"sound": "Speech", "confidence": 0.1}],
                 "diagnostic_predictions": [{"sound": "Alarm", "confidence": 0.02}]}]}
WHISPER_DATA = {"text": "hello there", "audio_seconds": 10.0, "inference_seconds": 1.5, "num_windows": 1,
                "silent": False, "real_time_factor": 0.15, "device": "cpu"}
NR_DATA = {"input_file": "x.wav", "output_file": "enhanced/enhanced_audio.wav", "original_duration": 10.0,
           "enhanced_duration": 10.0, "original_sample_rate": 8000, "enhanced_sample_rate": 48000,
           "model_sample_rate": 48000, "status": "success"}


def all_success_results():
    return {S.NOISE_REDUCTION: stage(S.NOISE_REDUCTION, "success", NR_DATA, source="original"),
            S.VAD: stage(S.VAD, "success", VAD_DATA),
            S.TRANSCRIPTION: stage(S.TRANSCRIPTION, "success", WHISPER_DATA),
            S.DIARIZATION: stage(S.DIARIZATION, "success", DIAR_DATA),
            S.ENVIRONMENTAL: stage(S.ENVIRONMENTAL, "success", YAM_DATA, source="original")}


def combined(results, input_valid=True, config=None):
    return F.build_combined_result(
        run_id="run_test", created_at=F.utc_now_iso(), config=config or S.PipelineConfig(),
        input_meta={"file_name": "x.wav"} if input_valid else None, input_valid=input_valid,
        stage_results=results, audio_sources={}, errors=[], warnings=[], timing={})


class TestStatusRules(unittest.TestCase):
    def test_all_success(self):
        self.assertEqual(F.overall_status(all_success_results(), True), "success")

    def test_one_failure_is_partial(self):
        r = all_success_results()
        r[S.TRANSCRIPTION] = stage(S.TRANSCRIPTION, "failed")
        self.assertEqual(F.overall_status(r, True), "partial_success")

    def test_all_enabled_failed_is_failed(self):
        r = {s: stage(s, "failed") for s in S.STAGES}
        self.assertEqual(F.overall_status(r, True), "failed")

    def test_skipped_stages_do_not_count(self):
        r = all_success_results()
        r[S.DIARIZATION] = stage(S.DIARIZATION, "skipped")
        r[S.ENVIRONMENTAL] = stage(S.ENVIRONMENTAL, "skipped")
        self.assertEqual(F.overall_status(r, True), "success")
        r[S.VAD] = stage(S.VAD, "failed")
        self.assertEqual(F.overall_status(r, True), "partial_success")

    def test_failed_plus_skipped_only_is_failed(self):
        r = {s: stage(s, "skipped") for s in S.STAGES}
        r[S.VAD] = stage(S.VAD, "failed")
        self.assertEqual(F.overall_status(r, True), "failed")

    def test_invalid_input_is_failed(self):
        self.assertEqual(F.overall_status(all_success_results(), False), "failed")


class TestCombinedResult(unittest.TestCase):
    def test_valid_and_json_serialisable(self):
        d = combined(all_success_results())
        self.assertEqual(S.validate_combined_result(d), [])
        json.loads(json.dumps(d, allow_nan=False))
        self.assertEqual(d["summary"]["speaker_count"], 2)
        self.assertEqual(d["summary"]["speech_segment_count"], 2)
        self.assertEqual(d["summary"]["environmental_segment_count"], 2)
        self.assertTrue(d["summary"]["transcript_available"])
        self.assertFalse(d["processing"]["transcription"]["timing_available"])
        self.assertTrue(d["processing"]["environmental_sounds"]["experimental"])
        self.assertTrue(d["speech_segments_with_speakers"]["approximate"])

    def test_failed_stage_fields_are_null_not_zero(self):
        r = all_success_results()
        r[S.VAD] = stage(S.VAD, "failed")
        r[S.DIARIZATION] = stage(S.DIARIZATION, "failed")
        d = combined(r)
        vad, di = d["processing"]["vad"], d["processing"]["diarization"]
        for v in (vad["speech_segment_count"], vad["segments"], vad["speech_seconds"],
                  di["speaker_count"], di["segments"]):
            self.assertIsNone(v)
        self.assertIsNone(d["summary"]["speaker_count"])
        self.assertEqual(d["speech_segments_with_speakers"]["status"], "skipped")
        self.assertIsNone(d["speech_segments_with_speakers"]["segments"])

    def test_same_keys_whatever_the_status(self):
        ok = combined(all_success_results())
        bad = combined({s: stage(s, "failed") for s in S.STAGES})
        for s in S.STAGES:
            self.assertEqual(set(ok["processing"][s]), set(bad["processing"][s]), s)

    def test_empty_transcript_is_not_available(self):
        r = all_success_results()
        r[S.TRANSCRIPTION] = stage(S.TRANSCRIPTION, "success", {**WHISPER_DATA, "text": "", "silent": True})
        self.assertFalse(combined(r)["summary"]["transcript_available"])

    def test_validator_catches_contract_violations(self):
        d = combined(all_success_results())
        d["processing"]["environmental_sounds"]["source"] = "enhanced"
        self.assertTrue(any("original" in p for p in S.validate_combined_result(d)))
        d = combined(all_success_results())
        d["processing"]["transcription"]["timing_available"] = True
        self.assertTrue(S.validate_combined_result(d))
        d = combined(all_success_results())
        d["processing"]["vad"]["status"] = "failed"
        problems = S.validate_combined_result(d)
        self.assertTrue(any("success although" in p for p in problems))
        self.assertTrue(any("without an error" in p for p in problems))
        d = combined(all_success_results())
        del d["summary"]
        self.assertTrue(S.validate_combined_result(d))


class TestAssociation(unittest.TestCase):
    def test_overlap_math_and_overlapping_speakers_preserved(self):
        seg = F.associate_speakers(VAD_DATA["speech_segments"], DIAR_DATA["segments"])
        first = seg[0]   # VAD 0.5-2.5 ; S00 0.4-2.0 -> 1.5 s ; S01 1.5-3.0 -> 1.0 s
        self.assertEqual(first["primary_speaker"], "SPEAKER_00")
        self.assertEqual([s["speaker"] for s in first["speakers"]], ["SPEAKER_00", "SPEAKER_01"])
        self.assertAlmostEqual(first["speakers"][0]["overlap_seconds"], 1.5)
        self.assertAlmostEqual(first["speakers"][0]["overlap_ratio"], 0.75)
        self.assertAlmostEqual(first["speakers"][1]["overlap_ratio"], 0.5)
        self.assertTrue(first["multiple_speakers"])
        self.assertEqual(seg[1]["assignment"], "unassigned")   # 5-6 s: nobody
        self.assertIsNone(seg[1]["primary_speaker"])

    def test_same_speaker_turns_not_double_counted(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 2.0}, {"speaker": "A", "start": 1.0, "end": 3.0}]
        seg = F.associate_speakers([{"segment_id": 1, "start": 0.0, "end": 3.0}], diar)[0]
        self.assertAlmostEqual(seg["speakers"][0]["overlap_seconds"], 3.0)
        self.assertLessEqual(seg["speakers"][0]["overlap_ratio"], 1.0)

    def test_any_number_of_speakers(self):
        diar = [{"speaker": f"S{i}", "start": i, "end": i + 1.0} for i in range(5)]
        seg = F.associate_speakers([{"segment_id": 1, "start": 0.0, "end": 5.0}], diar)[0]
        self.assertEqual(len(seg["speakers"]), 5)

    def test_min_ratio_only_affects_flag(self):
        diar = [{"speaker": "A", "start": 0.0, "end": 9.5}, {"speaker": "B", "start": 9.5, "end": 10.0}]
        seg = F.associate_speakers([{"segment_id": 1, "start": 0.0, "end": 10.0}], diar, 0.10)[0]
        self.assertEqual(len(seg["speakers"]), 2)       # B (5 %) still listed
        self.assertFalse(seg["multiple_speakers"])      # but below the 10 % flag ratio

    def test_overlapping_regions(self):
        regions = F.overlapping_speech_regions(DIAR_DATA["segments"])
        self.assertEqual(regions, [{"start": 1.5, "end": 2.0, "speakers": ["SPEAKER_00", "SPEAKER_01"],
                                    "duration": 0.5}])
        self.assertEqual(F.overlapping_speech_regions([{"speaker": "A", "start": 0, "end": 1},
                                                       {"speaker": "B", "start": 1, "end": 2}]), [])


class TestYamnetViews(unittest.TestCase):
    def test_label_summary(self):
        summary = F.yamnet_label_summary(YAM_DATA["segments"])
        self.assertEqual(summary[0], {"sound": "Speech", "max_confidence": 0.9,
                                      "first_seen_seconds": 0.0, "patches_in_top_k": 2})
        self.assertEqual(summary[1]["sound"], "Vehicle horn")
        self.assertEqual(summary[1]["max_confidence"], 0.62)

    def test_raw_kept_and_filter_optional(self):
        r = all_success_results()
        env = combined(r)["processing"]["environmental_sounds"]
        self.assertIsNone(env["filtered"])
        self.assertEqual(env["segments"], YAM_DATA["segments"])         # raw, incl. diagnostics
        env = combined(r, config=S.PipelineConfig(yamnet_threshold=0.5))["processing"]["environmental_sounds"]
        self.assertEqual(env["filtered"]["segment_count"], 2)
        self.assertEqual(env["filtered"]["segments"][1]["predictions"], [{"sound": "Vehicle horn", "confidence": 0.62}])
        self.assertEqual(env["segments"], YAM_DATA["segments"])         # raw unchanged by filtering


class TestSanitising(unittest.TestCase):
    def test_paths_users_and_tokens_removed(self):
        root = Path(tempfile.gettempdir()) / "alice_private" / "member1_audio_ml"
        msg = (f"failed reading {root / 'models'} and {root.as_posix()}/x and "
               f"{Path.home() / 'secret.txt'} with token=hf_abcdefghijklmnopqrstuvwxyz "
               f"and Bearer abcdefghijkl1234")
        out = F.sanitize_message(msg, project_root=root)
        self.assertNotIn("alice_private", out)
        self.assertNotIn(str(Path.home()), out)
        self.assertNotIn("hf_abcdefghijklmnop", out)
        self.assertNotIn("abcdefghijkl1234", out)
        self.assertIn("<project>", out)

    def test_other_absolute_paths_shortened_urls_kept(self):
        cases = {
            r"cannot open C:\Users\Priya\Desktop\rec.wav now": "cannot open <path>/rec.wav now",
            "cannot open /home/priya/data/rec.wav": "cannot open <path>/rec.wav",
            "file D:/member1/x.wav": "file <path>/x.wav",
            "see https://huggingface.co/pyannote/speaker-diarization-3.1": "see https://huggingface.co/pyannote/speaker-diarization-3.1",
            "relative models/whisper/config.json ok": "relative models/whisper/config.json ok",
            "ratio 3/4": "ratio 3/4",
        }
        for msg, expected in cases.items():
            self.assertEqual(F.sanitize_message(msg), expected)

    def test_long_message_truncated(self):
        self.assertLess(len(F.sanitize_message("x" * 5000)), 700)

    def test_paths_made_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            inp = Path(tmp) / "elsewhere" / "rec.wav"
            data = {"input_file": str(inp), "output_file": str(run_dir / "enhanced" / "e.wav"),
                    "nested": [{"audio_file": str(inp)}], "text": str(inp)}
            out = F.sanitize_paths(data, run_dir, PROJECT_ROOT, inp)
            self.assertEqual(out["input_file"], "rec.wav")
            self.assertEqual(out["output_file"], "enhanced/e.wav")
            self.assertEqual(out["nested"][0]["audio_file"], "rec.wav")
            self.assertEqual(out["text"], str(inp))        # only path fields are rewritten


class TestJsonWriting(unittest.TestCase):
    def test_write_json_parseable_and_no_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sub" / "a.json"
            F.write_json(p, {"x": 1, "t": "ünïcode"})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"x": 1, "t": "ünïcode"})
            with self.assertRaises(ValueError):
                F.write_json(Path(tmp) / "b.json", {"x": math.nan})
            self.assertFalse((Path(tmp) / "b.json").exists())
            self.assertEqual([f.name for f in (Path(tmp)).iterdir()], ["sub"])  # no temp files left


class TestConfig(unittest.TestCase):
    def test_invalid_configs(self):
        for kwargs in ({"diarization_source": "denoised"}, {"yamnet_top_k": 0}, {"yamnet_threshold": 1.5},
                       {"association_min_overlap_ratio": -0.1},
                       {"enable_noise_reduction": False, "enable_vad": False, "enable_transcription": False,
                        "enable_diarization": False, "enable_yamnet": False}):
            with self.assertRaises(PipelineConfigError, msg=str(kwargs)):
                S.PipelineConfig(**kwargs).validate()
        S.PipelineConfig().validate()


class TestAudioValidation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_valid_stereo_metadata(self):
        p = write_tone(self.tmp / "a.wav", seconds=2.0, sr=8000, channels=2)
        meta = validate_audio_file(p)
        self.assertEqual((meta["sample_rate"], meta["channels"], meta["frames"]), (8000, 2, 16000))
        self.assertAlmostEqual(meta["duration_seconds"], 2.0)
        self.assertEqual(meta["sha256"], sha256_of_file(p))
        self.assertEqual(meta["warnings"], [])
        self.assertIsInstance(meta["rms_dbfs"], float)

    def test_flac_and_rates(self):
        for sr in (8000, 22050, 44100, 48000):
            meta = validate_audio_file(write_tone(self.tmp / f"t{sr}.flac", sr=sr))
            self.assertEqual(meta["sample_rate"], sr)

    def test_missing(self):
        with self.assertRaisesRegex(InputValidationError, "not found"):
            validate_audio_file(self.tmp / "nope.wav")

    def test_directory(self):
        (self.tmp / "d.wav").mkdir()
        with self.assertRaisesRegex(InputValidationError, "Not a file"):
            validate_audio_file(self.tmp / "d.wav")

    def test_unsupported_extension(self):
        p = self.tmp / "a.m4a"
        p.write_bytes(b"x" * 100)
        with self.assertRaisesRegex(InputValidationError, "Unsupported"):
            validate_audio_file(p)

    def test_empty_file(self):
        p = self.tmp / "e.wav"
        p.write_bytes(b"")
        with self.assertRaisesRegex(InputValidationError, "empty"):
            validate_audio_file(p)

    def test_corrupt_file(self):
        p = self.tmp / "c.wav"
        p.write_bytes(b"RIFF\x00\x00garbage" * 40)
        with self.assertRaisesRegex(InputValidationError, "could not be read"):
            validate_audio_file(p)

    def test_header_only_no_samples(self):
        p = self.tmp / "z.wav"
        sf.write(str(p), np.zeros(0), 16000)
        with self.assertRaisesRegex(InputValidationError, "no samples|could not be read"):
            validate_audio_file(p)

    def test_too_short(self):
        with self.assertRaisesRegex(InputValidationError, "too short"):
            validate_audio_file(write_tone(self.tmp / "s.wav", seconds=0.05))

    def test_nan_values(self):
        p = self.tmp / "n.wav"
        x = np.zeros(16000, dtype=np.float32)
        x[100] = np.nan
        sf.write(str(p), x, 16000, subtype="FLOAT")
        with self.assertRaisesRegex(InputValidationError, "NaN"):
            validate_audio_file(p)

    def test_silent_warns_but_passes(self):
        p = self.tmp / "q.wav"
        sf.write(str(p), np.zeros(16000), 16000)
        meta = validate_audio_file(p)
        self.assertTrue(any("silent" in w for w in meta["warnings"]))
        self.assertIsNone(meta["rms_dbfs"])

    def test_clipping_warning(self):
        p = self.tmp / "k.wav"
        sf.write(str(p), np.full(16000, 1.5, dtype=np.float32), 16000, subtype="FLOAT")
        self.assertTrue(any("clipped" in w for w in validate_audio_file(p)["warnings"]))


if __name__ == "__main__":
    unittest.main()
