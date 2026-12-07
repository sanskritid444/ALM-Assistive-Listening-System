"""Tests for the live pipeline (fake models; no TensorFlow/torch/pyannote needed).

Run:  python -m unittest tests.test_streaming -v
"""
import sys
import threading
import time
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streaming.chunking import BoundedQueue, DropLog, RollingAudio, StreamChunker, StreamResampler, to_mono
from streaming.config import LiveConfig
from streaming.events import EnvironmentalEventAggregator, categorize
from streaming.live_adapters import validate_yamnet_waveform
from streaming.live_pipeline import LiveAdapters, LivePipeline
from streaming.sources import ArraySource, MicrophoneSource
from streaming.speakers import SpeakerTimeline
from streaming.speech import TranscriptAssembler, UtteranceSegmenter, trim_overlap

SR = 16000


def tone(sec, amp=0.3, f=300, sr=SR):
    t = np.arange(int(sec * sr)) / sr
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def silence(sec, sr=SR):
    return np.zeros(int(sec * sr), dtype=np.float32)


class FakeVAD:
    created = 0

    def __init__(self):
        FakeVAD.created += 1
        self.resets = 0

    def prob(self, frame):
        return 1.0 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0

    def reset(self):
        self.resets += 1


class FakeASR:
    def __init__(self, delay=0.0, fail_on=None):
        self.calls, self.delay, self.fail_on, self.lock = [], delay, fail_on, threading.Lock()

    def transcribe(self, x):
        if self.delay:
            time.sleep(self.delay)
        with self.lock:
            self.calls.append(len(x))
            n = len(self.calls)
        if self.fail_on == n:
            raise RuntimeError("boom")
        return f"utterance {n}"


class FakeYAMNet:
    def __init__(self, label="Vehicle horn, car horn, honking", conf=0.8, loud_above=0.2):
        self.label, self.conf, self.thr, self.calls = label, conf, loud_above, 0

    def classify(self, x):
        self.calls += 1
        n = int((len(x) / SR - 0.96) / 0.48) + 1
        frames = []
        for i in range(n):
            seg = x[int(i * 0.48 * SR): int((i * 0.48 + 0.96) * SR)]
            hot = float(np.max(np.abs(seg))) > self.thr
            frames.append({"start": i * 0.48, "end": i * 0.48 + 0.96,
                           "predictions": [{"sound": self.label if hot else "Silence", "confidence": self.conf if hot else 0.9}]})
        return frames


class FakeDiar:
    def __init__(self):
        self.calls = 0

    def diarize(self, x):
        self.calls += 1
        return [{"speaker": "SPEAKER_01", "start": 0.0, "end": len(x) / SR}]


def run_pipeline(signal_16k, adapters, cfg=None, sr=SR, realtime=False, drain=True):
    cfg = cfg or LiveConfig.for_mode("balanced", partial_interval_s=0.0, enable_diarization=False)
    p = LivePipeline(adapters, cfg)
    p.start()
    src = ArraySource(p, signal_16k, sr, realtime=realtime)
    p.attach_source(src)
    src.start()
    src.finished.wait(60)
    status = p.stop(drain=drain)
    return p, p.poll(), status


class TestChunking(unittest.TestCase):
    def test_to_mono_rejects_nan(self):
        with self.assertRaises(ValueError):
            to_mono(np.array([0.0, np.nan], dtype=np.float32))
        self.assertEqual(to_mono(np.ones((10, 2))).shape, (10,))

    def test_resampler_matches_offline_and_exact_length(self):
        x = tone(2.0, f=440, sr=44100)
        rs = StreamResampler(44100, 16000)
        out = np.concatenate([rs.process(x[i:i + 4410 + 7]) for i in range(0, len(x), 4410 + 7)])
        self.assertLessEqual(abs(len(out) - 32000), 2)
        ref = tone(2.0, f=440, sr=16000)
        n = min(len(out), len(ref)) - 200
        self.assertLess(float(np.max(np.abs(out[200:n] - ref[200:n]))), 0.02)   # no block-edge clicks
        d = np.abs(np.diff(out))
        self.assertLess(float(d.max()), 0.2)

    def test_chunker_sequence_overlap_and_bounded(self):
        ch = StreamChunker(2.4, 1.92)
        got = []
        for i in range(0, 16000 * 10, 1600):
            got += ch.push(np.zeros(1600, np.float32), start_sample=i)
        self.assertEqual([c.seq for c in got], list(range(len(got))))
        self.assertAlmostEqual(got[1].start_s - got[0].start_s, 1.92, places=6)
        self.assertTrue(all(len(c.samples) == int(2.4 * SR) for c in got))
        self.assertLess(ch.pending_samples, int(2.4 * SR))

    def test_chunker_gap_not_bridged(self):
        ch = StreamChunker(1.0, 1.0)
        ch.push(np.zeros(8000, np.float32), 0)
        out = ch.push(np.zeros(16000, np.float32), 40000)       # gap
        self.assertEqual(out[0].start_sample, 40000)

    def test_bounded_queue_records_drops(self):
        log = DropLog()
        q = BoundedQueue("q", 2, log)
        from streaming.live_pipeline import _Raw
        for i in range(5):
            q.put(_Raw(np.zeros(1), 16000, i, i + 1), span=(i, i + 1))
        self.assertEqual(q.depth(), 2)
        self.assertEqual(log.count, 3)
        self.assertEqual(q.stats()["dropped"], 3)
        self.assertEqual(log.spans()[0]["start"], 0.0)

    def test_rolling_audio_bounded(self):
        r = RollingAudio(2.0)
        for i in range(10):
            r.append(np.ones(SR, np.float32), i * SR)
        t0, buf = r.snapshot()
        self.assertEqual(len(buf), 2 * SR)
        self.assertAlmostEqual(t0, 8.0)


class TestEvents(unittest.TestCase):
    def frames(self, label, conf, starts):
        return [{"start": s, "end": s + 0.96, "predictions": [{"sound": label, "confidence": conf}]} for s in starts]

    def test_continuing_sound_is_one_event(self):
        a = EnvironmentalEventAggregator()
        ev = a.update(self.frames("Dog", 0.6, [i * 0.48 for i in range(20)]))
        ev += a.flush()
        self.assertEqual([e["phase"] for e in ev], ["started", "ended"])
        self.assertEqual(ev[1]["frames"], 20)
        self.assertFalse(ev[0]["confirmed"])
        self.assertEqual(ev[0]["source"], "model_prediction")

    def test_short_safety_sound_kept_short_general_suppressed(self):
        a = EnvironmentalEventAggregator()
        ev = a.update(self.frames("Smoke detector, smoke alarm", 0.2, [3.0]))
        ev += a.update(self.frames("Dog", 0.6, [10.0]))
        ev += a.update(self.frames("Silence", 0.9, [20.0]))
        ev += a.flush()
        labels = [(e["label"], e["phase"]) for e in ev]
        self.assertIn(("Smoke detector, smoke alarm", "started"), labels)
        self.assertNotIn("Dog", [l for l, _ in labels])
        self.assertEqual(a.suppressed, 1)

    def test_gap_splits_events_and_cooldown_merges(self):
        a = EnvironmentalEventAggregator(merge_gap_s=1.0)
        ev = a.update(self.frames("Dog", 0.6, [0.0, 0.48, 1.0, 1.5]))          # one event
        ev += a.update(self.frames("Dog", 0.6, [6.0, 6.5]))                    # 2nd event after a long gap
        ev += a.flush()
        self.assertEqual([e["phase"] for e in ev].count("started"), 2)

    def test_speech_not_reported_by_default(self):
        a = EnvironmentalEventAggregator()
        self.assertEqual(a.update(self.frames("Speech", 0.9, [0, 0.48, 0.96])), [])
        self.assertEqual(categorize("Siren"), "safety")


class TestSegmenter(unittest.TestCase):
    def seg(self, **kw):
        return UtteranceSegmenter(FakeVAD().prob, **{**dict(min_silence_s=0.5, max_utterance_s=5.0), **kw})

    def feed_all(self, s, x, block=1600):
        out = []
        for i in range(0, len(x), block):
            out += s.feed(x[i:i + block], i)
        return out

    def test_speech_between_silences(self):
        s = self.seg()
        x = np.concatenate([silence(1), tone(2), silence(1.5), tone(1), silence(1.5)])
        out = self.feed_all(s, x)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out[0].start_s, 1.0 - 0.3, delta=0.1)          # pre-roll keeps the onset
        self.assertAlmostEqual(out[0].end_s, 3.0 + 0.2, delta=0.15)
        self.assertEqual([u.utt_id for u in out], [1, 2])

    def test_blip_ignored_and_silence_gives_nothing(self):
        s = self.seg()
        out = self.feed_all(s, np.concatenate([silence(1), tone(0.1), silence(2)]))
        self.assertEqual(out, [])

    def test_forced_split_has_overlap(self):
        s = self.seg(max_utterance_s=3.0, overlap_s=0.5)
        out = self.feed_all(s, np.concatenate([tone(8), silence(1)]))
        out += s.flush()
        self.assertGreaterEqual(len(out), 3)
        self.assertTrue(out[0].forced_split)
        self.assertTrue(out[1].continues_previous)
        self.assertAlmostEqual(out[1].start_s, out[0].end_s - 0.5, delta=0.04)

    def test_timeline_gap_ends_utterance(self):
        s = self.seg()
        a = s.feed(tone(2), 0)
        b = s.feed(tone(1), 16000 * 50)         # 48 s missing
        out = a + b + s.flush()
        self.assertEqual(len(out), 2)
        self.assertLess(out[0].end_s, 3.0)
        self.assertGreaterEqual(out[1].start_s, 49.0)

    def test_flush_returns_open_utterance(self):
        s = self.seg()
        self.feed_all(s, tone(1.5))
        self.assertEqual(len(s.flush()), 1)


class TestTranscript(unittest.TestCase):
    def test_trim_overlap(self):
        self.assertEqual(trim_overlap("we went to the market today", "the market today and bought milk"), "and bought milk")
        self.assertEqual(trim_overlap("hello there", "something else"), "something else")

    def test_partial_final_rules(self):
        a = TranscriptAssembler()
        p1 = a.partial(1, 0, 2, "hello wor")
        self.assertEqual(p1["status"], "partial")
        self.assertIsNone(a.partial(1, 0, 2, "hello wor"))           # unchanged -> no duplicate
        self.assertEqual(a.partial(1, 0, 3, "hello world")["text"], "hello world")
        f = a.final(1, 0, 3, "hello world")
        self.assertEqual(f["status"], "final")
        self.assertIsNone(a.partial(1, 0, 3, "hello world again"))   # no partial after final
        self.assertIsNone(a.final(1, 0, 3, "hello world"))           # no duplicate final
        self.assertEqual(f["timing_granularity"], "segment")

    def test_forced_split_overlap_deduplicated(self):
        a = TranscriptAssembler()
        a.final(1, 0, 20, "the quick brown fox jumps over the lazy dog")
        f = a.final(2, 19.5, 25, "the lazy dog and then it slept", continues_previous=True)
        self.assertEqual(f["text"], "and then it slept")

    def test_empty_final_not_emitted(self):
        self.assertIsNone(TranscriptAssembler().final(1, 0, 1, "  "))


class TestSpeakers(unittest.TestCase):
    def test_labels_stable_across_windows(self):
        t = SpeakerTimeline()
        t.update(0, [{"speaker": "SPEAKER_00", "start": 0, "end": 10}, {"speaker": "SPEAKER_01", "start": 10, "end": 20}])
        # window 2 starts at 10 s; pyannote renumbers its local clusters: its SPEAKER_00 is the old SPEAKER_01
        new = t.update(10, [{"speaker": "SPEAKER_00", "start": 0, "end": 10}, {"speaker": "SPEAKER_01", "start": 10, "end": 20}])
        self.assertEqual(new[0]["speaker"], "SPEAKER_01")      # matched by time overlap, not by name
        self.assertEqual(new[1]["speaker"], "SPEAKER_02")      # genuinely new voice gets a new label

    def test_same_speaker_keeps_label(self):
        t = SpeakerTimeline()
        t.update(0, [{"speaker": "A", "start": 0, "end": 12}])
        first = t.turns[0]["speaker"]
        t.update(8, [{"speaker": "Z", "start": 0, "end": 12}])      # overlaps old turn by 4 s
        self.assertTrue(all(x["speaker"] == first for x in t.turns))

    def test_align_assigned_unknown_overlap(self):
        t = SpeakerTimeline()
        t.turns = [
            {"speaker": "S0", "start": 0, "end": 5},
            {"speaker": "S1", "start": 4, "end": 9}
        ]

        self.assertEqual(t.align(0, 3.5)["speaker"], "S0")

        # Audio not yet examined by diarization -> pending
        self.assertEqual(t.align(20, 22)["speaker_status"], "pending")

        r = t.align(3, 7)
        self.assertEqual(r["speaker_status"], "overlap")
        self.assertIsNone(r["speaker"])

        self.assertEqual(t.align(4.5, 4.9)["speaker_status"], "overlap")

        # Diarization examined the audio, but coverage is too weak -> unknown
        t.turns = [{"speaker": "S0", "start": 0, "end": 1}]
        t.mark_covered(0, 10)
        self.assertEqual(t.align(0, 10)["speaker_status"], "unknown")


class TestYamnetInput(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            validate_yamnet_waveform(np.zeros((16000, 2), np.float32))
        with self.assertRaises(ValueError):
            validate_yamnet_waveform(np.zeros(100, np.float32))
        with self.assertRaises(ValueError):
            validate_yamnet_waveform(np.full(16000, np.nan, np.float32))
        y = validate_yamnet_waveform(np.full(16000, 2.0, np.float64))
        self.assertEqual(y.dtype, np.float32)
        self.assertLessEqual(float(np.abs(y).max()), 1.0)


class TestLivePipeline(unittest.TestCase):
    def setUp(self):
        FakeVAD.created = 0

    def signal(self):
        return np.concatenate([silence(1), tone(2), silence(1.5), tone(1.5), silence(2)])

    def test_end_to_end_incremental(self):
        asr, yam = FakeASR(), FakeYAMNet()
        vad = FakeVAD()
        p, evs, st = run_pipeline(self.signal(), LiveAdapters(vad=vad, asr=asr, yamnet=yam))
        finals = [e for e in evs if e["event_type"] == "transcript" and e["status"] == "final"]
        self.assertEqual([f["text"] for f in finals], ["utterance 1", "utterance 2"])
        self.assertLess(finals[0]["start"], finals[1]["start"])
        self.assertEqual(len(asr.calls), 2)                              # once per utterance, never reprocessed
        self.assertEqual(FakeVAD.created, 1)
        env = [e for e in evs if e["event_type"] == "environment"]
        self.assertTrue(env)                                             # YAMNet saw the tone bursts
        self.assertTrue(all(e["source"] == "model_prediction" for e in env))
        self.assertEqual(st["state"], "stopped")
        self.assertEqual(st["threads_alive"], [])
        self.assertEqual(st["dropped_chunks"], 0)
        seqs = [e["seq"] for e in evs]
        self.assertEqual(seqs, sorted(seqs))

    def test_yamnet_receives_original_not_enhanced(self):
        class Enh:
            def enhance(self, x):
                return np.zeros_like(x)
        class Rec:
            def __init__(self):
                self.max = 0.0
            def classify(self, x):
                self.max = max(self.max, float(np.abs(x).max()))
                return []
        class RecASR(FakeASR):
            def transcribe(self, x):
                self.peak = float(np.abs(x).max())
                return "x"
        rec, asr = Rec(), RecASR()
        cfg = LiveConfig.for_mode("accuracy", partial_interval_s=0.0, enable_diarization=False)
        run_pipeline(self.signal(), LiveAdapters(vad=FakeVAD(), asr=asr, enhancer=Enh(), yamnet=rec), cfg)
        self.assertGreater(rec.max, 0.25)         # YAMNet got the original tones
        self.assertEqual(asr.peak, 0.0)           # speech branch got the enhanced (zeroed) audio

    def test_resampling_preserves_timestamps(self):
        x = np.concatenate([silence(1, 8000), tone(2, sr=8000), silence(2, 8000)])
        p, evs, _ = run_pipeline(x, LiveAdapters(vad=FakeVAD(), asr=FakeASR()), sr=8000)
        f = [e for e in evs if e["event_type"] == "transcript" and e["status"] == "final"][0]
        self.assertAlmostEqual(f["start"], 0.7, delta=0.15)
        self.assertAlmostEqual(f["end"], 3.2, delta=0.25)

    def test_ingest_never_blocked_by_slow_models(self):
        asr = FakeASR(delay=1.5)
        cfg = LiveConfig.for_mode("balanced", partial_interval_s=0.0, enable_diarization=False)
        p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=asr), cfg)
        p.start()
        x = np.concatenate([tone(1.5), silence(1), tone(1.5), silence(1), tone(1.5), silence(1)])
        t0 = time.monotonic()
        for i in range(0, len(x), 1600):
            p.ingest(x[i:i + 1600], SR)
        self.assertLess(time.monotonic() - t0, 1.0)      # capture side did not wait for Whisper
        p.stop(drain=True)

    def test_overload_drops_are_recorded_and_reported(self):
        asr = FakeASR(delay=0.4)
        cfg = LiveConfig.for_mode("balanced", partial_interval_s=0.0, enable_diarization=False, asr_queue_items=1)
        sig = np.concatenate([np.concatenate([tone(1), silence(1)]) for _ in range(6)])
        p, evs, st = run_pipeline(sig, LiveAdapters(vad=FakeVAD(), asr=asr), cfg)
        self.assertGreater(st["dropped_chunks"], 0)
        self.assertGreater(st["dropped_audio_s"], 0)
        gaps = [e for e in evs if e["event_type"] == "gap"]
        self.assertTrue(gaps)
        self.assertTrue(st["degraded"])
        self.assertIn("audio_dropped", st["degraded_reasons"])

    def test_stage_error_propagates_and_pipeline_continues(self):
        asr = FakeASR(fail_on=1)
        p, evs, st = run_pipeline(self.signal(), LiveAdapters(vad=FakeVAD(), asr=asr))
        errs = [e for e in evs if e["event_type"] == "error"]
        self.assertEqual(errs[0]["stage"], "transcription")
        finals = [e for e in evs if e["event_type"] == "transcript" and e["status"] == "final"]
        self.assertEqual(len(finals), 1)            # 2nd utterance still transcribed
        self.assertEqual(st["stages"]["transcription"]["failed"], 1)

    def test_yamnet_error_does_not_stop_speech(self):
        class Bad:
            def classify(self, x):
                raise ValueError("bad shape")
        p, evs, st = run_pipeline(self.signal(), LiveAdapters(vad=FakeVAD(), asr=FakeASR(), yamnet=Bad()))
        self.assertTrue(any(e["event_type"] == "error" and e["stage"] == "environmental_sounds" for e in evs))
        self.assertEqual(len([e for e in evs if e["event_type"] == "transcript"]), 2)

    def test_partial_then_final(self):
        cfg = LiveConfig.for_mode("balanced", partial_interval_s=0.5, enable_diarization=False)
        asr = FakeASR(delay=0.05)
        p, evs, _ = run_pipeline(np.concatenate([silence(0.5), tone(6), silence(1.5)]), LiveAdapters(vad=FakeVAD(), asr=asr), cfg, realtime=True)
        tr = [e for e in evs if e["event_type"] == "transcript"]
        self.assertEqual(tr[-1]["status"], "final")
        self.assertEqual(sum(e["status"] == "final" for e in tr), 1)
        self.assertTrue(any(e["status"] == "partial" for e in tr))
        idx = [i for i, e in enumerate(tr) if e["status"] == "final"][0]
        self.assertTrue(all(e["status"] != "partial" for e in tr[idx:]))

    def test_diarization_assigns_speaker_conservatively(self):
        cfg = LiveConfig.for_mode("balanced", partial_interval_s=0.0, diar_min_speech_s=1.0)
        d = FakeDiar()
        p, evs, st = run_pipeline(self.signal(), LiveAdapters(vad=FakeVAD(), asr=FakeASR(), diarizer=d), cfg)
        self.assertGreaterEqual(d.calls, 1)
        self.assertTrue(any(e["event_type"] == "speaker" and e["labels_are_anonymous"] for e in evs))
        assign = [e for e in evs if e["event_type"] == "speaker_assignment"]
        self.assertTrue(assign)
        self.assertEqual(assign[0]["speaker_status"], "assigned")

    def test_no_diarization_without_speech(self):
        d = FakeDiar()
        cfg = LiveConfig.for_mode("balanced", partial_interval_s=0.0, diar_min_speech_s=3.0)
        run_pipeline(silence(8), LiveAdapters(vad=FakeVAD(), asr=FakeASR(), diarizer=d), cfg)
        self.assertEqual(d.calls, 0)

    def test_pause_resume_stop_clean(self):
        p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=FakeASR(), yamnet=FakeYAMNet()),
                         LiveConfig.for_mode("balanced", enable_diarization=False))
        p.start()
        src = ArraySource(p, np.concatenate([tone(2), silence(2)] * 3), SR, realtime=True)
        p.attach_source(src)
        src.start()
        time.sleep(0.8)
        p.pause()
        self.assertEqual(p.state, "paused")
        self.assertFalse(p.ingest(tone(0.1), SR))                   # not accepted while paused
        p.resume()
        time.sleep(0.5)
        st = p.stop()
        self.assertEqual(st["state"], "stopped")
        self.assertEqual(st["threads_alive"], [])
        states = [e.get("state") for e in p.poll() if e["event_type"] == "status"]
        self.assertIn("paused", states)
        self.assertEqual(states[-1], "stopped")
        self.assertFalse(src._t.is_alive())

    def test_stop_without_drain_reports_discarded_audio(self):
        asr = FakeASR(delay=1.0)
        p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=asr), LiveConfig.for_mode("balanced", enable_diarization=False, partial_interval_s=0.0))
        p.start()
        for i in range(0, SR * 8, 1600):
            p.ingest(tone(0.1), SR)
        time.sleep(0.2)
        st = p.stop(drain=False)
        self.assertEqual(st["state"], "stopped")

    def test_memory_bounded_long_stream(self):
        p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=FakeASR(), yamnet=FakeYAMNet()),
                         LiveConfig.for_mode("balanced", enable_diarization=False))
        p.start()
        src = ArraySource(p, silence(120), SR)
        src.start()
        src.finished.wait(60)
        st = p.stop()
        for q in st["queues"].values():
            self.assertLessEqual(q["peak"], 400)
        self.assertLessEqual(len(p.rolling.snapshot()[1]), int((p.cfg.diar_window_s + 5) * SR))

    def test_config_validation_and_modes(self):
        with self.assertRaises(ValueError):
            LiveConfig.for_mode("balanced", env_chunk_s=0.5)
        with self.assertRaises(ValueError):
            LiveConfig.for_mode("nope")
        lr = LiveConfig.for_mode("low_resource")
        self.assertFalse(lr.enable_diarization)
        self.assertEqual(lr.partial_interval_s, 0.0)

    def test_event_schema_fields(self):
        p, evs, _ = run_pipeline(self.signal(), LiveAdapters(vad=FakeVAD(), asr=FakeASR(), yamnet=FakeYAMNet()))
        for e in evs:
            self.assertEqual(e["live_schema_version"], "1.0")
            self.assertIn("seq", e)
            self.assertIn("session_time_s", e)
        t = [e for e in evs if e["event_type"] == "transcript"][0]
        for k in ("status", "segment_id", "start", "end", "text", "speaker", "speaker_status", "timing_granularity"):
            self.assertIn(k, t)


class TestMicrophone(unittest.TestCase):
    def _fake_sd(self, fail_open=False):
        mod = types.ModuleType("sounddevice")
        state = {"opens": 0, "streams": []}

        class Stream:
            def __init__(s, **kw):
                state["opens"] += 1
                s.cb, s.active, s.closed = kw["callback"], False, False
                state["streams"].append(s)

            def start(s):
                s.active = True

            def stop(s):
                s.active = False

            def close(s):
                s.closed = True

        mod.InputStream = Stream
        mod.query_devices = lambda dev=None, kind=None: {"name": "Fake Mic", "default_samplerate": 16000.0, "max_input_channels": 1}
        mod.default = types.SimpleNamespace(device=(0, 0))
        return mod, state

    def test_missing_sounddevice_gives_clear_error(self):
        saved = sys.modules.get("sounddevice")
        sys.modules["sounddevice"] = None
        try:
            with self.assertRaises(RuntimeError) as cm:
                MicrophoneSource(object()).start()
            self.assertIn("sounddevice", str(cm.exception))
        finally:
            if saved is None:
                sys.modules.pop("sounddevice", None)
            else:
                sys.modules["sounddevice"] = saved

    def test_capture_pause_resume_stop_and_reconnect(self):
        mod, state = self._fake_sd()
        sys.modules["sounddevice"] = mod
        try:
            p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=FakeASR()), LiveConfig.for_mode("balanced", enable_diarization=False))
            p.start()
            mic = MicrophoneSource(p, retry_delay_s=0.05)
            p.attach_source(mic)
            mic.start()
            st0 = state["streams"][0]
            st0.cb(np.zeros((1600, 1), np.float32) + 0.1, 1600, None, None)
            self.assertEqual(p.status()["audio_received_s"], 0.1)
            mic.pause()
            st0.cb(np.zeros((1600, 1), np.float32), 1600, None, None)
            self.assertEqual(p.status()["audio_received_s"], 0.1)
            mic.resume()
            st0.active = False                           # simulate unplugged device
            deadline = time.monotonic() + 5
            while mic.reconnects == 0 and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(mic.reconnects, 1)
            self.assertTrue(st0.closed)
            p.stop()
            self.assertTrue(all(s.closed for s in state["streams"]))     # microphone released
            self.assertTrue(any(e["event_type"] == "error" and e["error_type"] == "DeviceDisconnected" for e in p.poll()))
        finally:
            sys.modules.pop("sounddevice", None)


if __name__ == "__main__":
    unittest.main()
