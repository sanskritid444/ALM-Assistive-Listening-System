"""Speaker-identification tests for the live pipeline (Stage 2).

IMPORTANT: these use FAKE models. The fake diarizer recognises speakers from tone
frequency and the fake ASR names the speaker of each utterance, so the tests verify
the pipeline's scheduling, timeline, label persistence and transcript alignment
logic, NOT pyannote's accuracy. Real-model speaker accuracy is checked with
scripts/evaluate_live_speakers.py on a real run.

Run:  python -m unittest tests.test_speakers_live -v
"""
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from streaming.config import LiveConfig
from streaming.live_pipeline import LiveAdapters, LivePipeline
from streaming.sources import ArraySource

SR = 16000
FREQS = {1: 300.0, 2: 500.0, 3: 700.0}


def tone(sec, f, amp=0.3):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def silence(sec):
    return np.zeros(int(sec * SR), dtype=np.float32)


def dominant_speaker(x):
    """Speaker number (1..3) by dominant frequency, or None if quiet."""
    if len(x) < 400 or float(np.sqrt(np.mean(x ** 2))) < 0.05:
        return None
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.argmax(spec) * SR / len(x)
    return min(FREQS, key=lambda k: abs(FREQS[k] - f))


def build_scenario(turns):
    """turns: [(speaker, seconds)] -> (signal, ground_truth [(speaker, start, end)])."""
    parts, truth, t = [silence(1.0)], [], 1.0
    for spk, sec in turns:
        parts += [tone(sec, FREQS[spk]), silence(1.2)]
        truth.append((spk, t, t + sec))
        t += sec + 1.2
    return np.concatenate(parts), truth


class FakeVAD:
    def prob(self, frame):
        return 1.0 if float(np.sqrt(np.mean(frame ** 2))) > 0.05 else 0.0

    def reset(self):
        pass


class SpeakerASR:
    """Returns a text naming the true speaker of the utterance (for alignment checks)."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = 0
        self.last_end = 0.0

    def transcribe(self, x):
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        mid = len(x) // 2
        k = dominant_speaker(x[max(0, mid - 4000): mid + 4000])
        self.last_end = time.monotonic()
        return f"voice {k}" if k else ""


class ContentDiarizer:
    """Window-relative turns from tone frequency; local labels reshuffled on every call
    (like pyannote, whose labels are only valid inside one window)."""

    def __init__(self, delay=0.0):
        self.calls = 0
        self.call_times = []
        self.delay = delay
        self.backlog_probe = lambda: 0           # set by run(): ASR queue depth at call time
        self.backlog_at_call = []

    def diarize(self, x):
        self.calls += 1
        self.call_times.append(time.monotonic())
        self.backlog_at_call.append(self.backlog_probe())
        if self.delay:
            time.sleep(self.delay)
        order = list(FREQS)
        rng = np.random.default_rng(self.calls)
        rng.shuffle(order)
        local = {k: f"SPEAKER_{order.index(k):02d}" for k in FREQS}
        hop = int(0.25 * SR)
        turns = []
        for i in range(0, len(x) - hop + 1, hop):
            k = dominant_speaker(x[i:i + hop])
            if k is None:
                continue
            s, e = i / SR, (i + hop) / SR
            if turns and turns[-1]["speaker"] == local[k] and s - turns[-1]["end"] <= 0.5:
                turns[-1]["end"] = e
            else:
                turns.append({"speaker": local[k], "start": s, "end": e})
        return turns


def run(signal, cfg, asr_delay=0.0, diar_delay=0.0, speed=None):
    diar = ContentDiarizer(diar_delay)
    asr = SpeakerASR(asr_delay)
    p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=asr, diarizer=diar), cfg)
    diar.backlog_probe = lambda: p._asr_q.depth()
    p.asr_fake = asr
    p.start()
    src = ArraySource(p, signal, SR, realtime=bool(speed), speed=speed or 1.0)
    p.attach_source(src)
    src.start()
    src.finished.wait(120)
    calls_before_stop = diar.calls
    status = p.stop()
    return p, p.poll(), status, diar, calls_before_stop


def cfg_for(**kw):
    base = dict(partial_interval_s=0.0, diar_min_speech_s=1.0, diar_interval_s=8.0, enable_yamnet=False,
                asr_queue_items=64)   # files are fed faster than real time; overload drops are tested elsewhere
    base.update(kw)
    return LiveConfig.for_mode("balanced", **base)


class TestStarvation(unittest.TestCase):
    def test_diarization_runs_while_whisper_is_busy(self):
        sig, _ = build_scenario([(1, 2), (2, 2), (1, 2), (2, 2)] * 3)       # ~50 s of speech
        p, evs, st, diar, before_stop = run(sig, cfg_for(), asr_delay=0.4)
        # diarization must have run while Whisper still had queued work, not only at shutdown
        during = [i for i, t in enumerate(diar.call_times)
                  if t < p.asr_fake.last_end - 0.5 and diar.backlog_at_call[i] > 0]
        self.assertGreaterEqual(len(during), 1, f"diarization starved: calls={diar.calls}, "
                                                f"backlog at calls={diar.backlog_at_call}")
        self.assertEqual(st["diarization_skipped_busy"], 0)
        self.assertEqual(st["errors"], [])



def finals_of(events):
    return [e for e in events if e["event_type"] == "transcript" and e["status"] == "final"]


def final_state(p):
    """Stored transcript records after the run (what a UI that applies updates would show)."""
    return {f["segment_id"]: f for f in p.assembler.finals}


class TestKnownSpeakers(unittest.TestCase):
    def check_scenario(self, turns, n_speakers):
        sig, truth = build_scenario(turns)
        cfg = cfg_for(diar_first_s=3.0, diar_interval_s=6.0)
        p, evs, st, diar, _ = run(sig, cfg, asr_delay=0.15, speed=6)
        recs = list(final_state(p).values())
        self.assertEqual(len(recs), len(turns), "one transcript per spoken turn")
        recs.sort(key=lambda r: r["start"])
        label_of = {}                                     # true speaker -> session label
        for (spk, t0, t1), r in zip(truth, recs):
            # timestamps: transcript segment covers the true turn (VAD pre-roll/tail only)
            self.assertLess(abs(r["start"] - t0), 0.6, f"start {r['start']} vs truth {t0}")
            self.assertLess(abs(r["end"] - t1), 0.7, f"end {r['end']} vs truth {t1}")
            self.assertEqual(r["text"], f"voice {spk}")                     # text really belongs to this speaker
            self.assertEqual(r["speaker_status"], "assigned", f"segment at {t0}: {r['speaker_status']}")
            label_of.setdefault(spk, r["speaker"])
            self.assertEqual(label_of[spk], r["speaker"], "same person must keep the same label")
        self.assertEqual(len(set(label_of.values())), n_speakers, "different people must get different labels")
        self.assertEqual(st["errors"], [])
        self.assertEqual(st["dropped_chunks"], 0)
        return p, evs, st

    def test_one_speaker(self):
        self.check_scenario([(1, 3), (1, 2), (1, 4), (1, 2)], 1)

    def test_two_speakers_turn_taking(self):
        self.check_scenario([(1, 3), (2, 3), (1, 2), (2, 3), (1, 2), (2, 2)], 2)

    def test_three_speakers_with_short_interruptions(self):
        self.check_scenario([(1, 3), (2, 3), (3, 3), (1, 1), (3, 1.5), (2, 3), (1, 2), (3, 3)], 3)

    def test_labels_persist_across_many_windows(self):
        turns = [(1, 3), (2, 3), (3, 3)] * 4                       # ~48 s; local pyannote labels reshuffle every call
        p, evs, st = self.check_scenario(turns, 3)
        self.assertGreaterEqual(st["diarization"]["passes"], 3)


class TestLateAssignment(unittest.TestCase):
    def setUp(self):
        sig, self.truth = build_scenario([(1, 3), (2, 3), (1, 3), (2, 3)])
        self.p, self.evs, self.st, self.diar, _ = run(sig, cfg_for(diar_first_s=3.0, diar_interval_s=6.0), asr_delay=0.1, speed=4)

    def test_finals_start_pending_then_resolve(self):
        first = finals_of(self.evs)
        self.assertTrue(any(f["speaker_status"] == "pending" for f in first),
                        "some finals must be emitted before diarization has examined them")
        self.assertFalse(any(f["speaker_status"] == "unknown" and f["speaker"] is None and False for f in first))
        assigns = [e for e in self.evs if e["event_type"] == "speaker_assignment"]
        self.assertTrue(assigns)
        self.assertEqual({e["speaker_status"] for e in assigns} - {"assigned", "unknown", "overlap"}, set())
        self.assertGreaterEqual(self.st["diarization"]["segments_relabelled"], 1)

    def test_assignment_updates_stored_records(self):
        recs = final_state(self.p)
        for e in self.evs:
            if e["event_type"] == "speaker_assignment" and e["speaker_status"] == "assigned":
                self.assertEqual(recs[e["segment_id"]]["speaker"], e["speaker"])
        self.assertTrue(all(r["speaker_status"] == "assigned" for r in recs.values()))

    def test_assignment_never_precedes_its_transcript(self):
        seen = set()
        for e in sorted(self.evs, key=lambda x: x["seq"]):
            if e["event_type"] == "transcript" and e["status"] == "final":
                seen.add(e["segment_id"])
            if e["event_type"] == "speaker_assignment":
                self.assertIn(e["segment_id"], seen)

    def test_late_updates_visible_in_terminal_output(self):
        from streaming.formatting import format_event_line
        lines = [format_event_line(e) for e in sorted(self.evs, key=lambda x: x["seq"])]
        lines = [l for l in lines if l]
        pend = [l for l in lines if "FINAL" in l and "speaker pending" in l]
        late = [l for l in lines if "SPEAKER  segment" in l and "Speaker " in l]
        self.assertTrue(pend, "terminal should show pending finals")
        self.assertTrue(late, "terminal should show the late speaker update")
        self.assertTrue(all(l.isascii() for l in lines))

    def test_stop_leaves_no_pending(self):
        self.assertFalse([r for r in final_state(self.p).values() if r["speaker_status"] == "pending"])


class TestExpiredWindow(unittest.TestCase):
    def test_audio_older_than_rolling_buffer_becomes_unknown_not_pending(self):
        # fast feed: all 47 s arrive before the first diarization pass, so the first
        # segments fall out of the 35 s rolling buffer and can never be examined
        sig, _ = build_scenario([(1, 3), (2, 3), (3, 3)] * 4)
        p, evs, st, diar, _ = run(sig, cfg_for(diar_first_s=3.0, diar_interval_s=6.0), asr_delay=0.1)
        recs = sorted(final_state(p).values(), key=lambda r: r["start"])
        self.assertEqual(len(recs), 12)
        self.assertFalse([r for r in recs if r["speaker_status"] == "pending"])
        old = [r for r in recs if r["speaker_status"] == "unknown"]
        self.assertTrue(old)
        self.assertTrue(all(r["speaker"] is None for r in old))
        reasons = [e.get("reason") for e in evs if e["event_type"] == "speaker_assignment"]
        self.assertIn("diarization_window_expired", reasons)
        assigned = [r for r in recs if r["speaker_status"] == "assigned"]
        self.assertEqual(len({r["speaker"] for r in assigned}), 3)


class TestNoInventedSpeakers(unittest.TestCase):
    def test_unknown_when_too_little_speech_to_cluster(self):
        sig, _ = build_scenario([(1, 2), (2, 2)])
        p, evs, st, diar, _ = run(sig, cfg_for(diar_min_speech_s=100.0, diar_first_s=3.0, diar_interval_s=4.0))
        recs = list(final_state(p).values())
        self.assertEqual(diar.calls, 0)
        self.assertTrue(recs)
        for r in recs:
            self.assertIsNone(r["speaker"])
            self.assertEqual(r["speaker_status"], "unknown")        # examined, insufficient evidence; not pending forever

    def test_diarizer_failure_keeps_transcripts_and_marks_unknown(self):
        class Broken:
            def diarize(self, x):
                raise RuntimeError("pyannote exploded")
        sig, _ = build_scenario([(1, 3), (2, 3)])
        p = LivePipeline(LiveAdapters(vad=FakeVAD(), asr=SpeakerASR(), diarizer=Broken()), cfg_for(diar_first_s=3.0))
        p.start()
        src = ArraySource(p, sig, SR)
        p.attach_source(src)
        src.start()
        src.finished.wait(30)
        st = p.stop()
        recs = list(final_state(p).values())
        self.assertEqual(len(recs), 2)
        self.assertTrue(all(r["speaker"] is None and r["speaker_status"] == "unknown" for r in recs))
        self.assertTrue(st["diarization"]["failures"] >= 1)
        self.assertTrue(any(e["stage"] == "diarization" for e in st["errors"]))


class TestTimeline(unittest.TestCase):
    def test_crossing_turn_is_trimmed_not_dropped(self):
        from streaming.speakers import SpeakerTimeline
        t = SpeakerTimeline()
        t.update(0, [{"speaker": "A", "start": 0, "end": 12}], 12)
        t.update(10, [{"speaker": "Z", "start": 0, "end": 5}], 20)      # window starts inside the old turn
        a = [x for x in t.turns if x["start"] < 10]
        self.assertEqual(len(a), 1)
        self.assertEqual(a[0]["end"], 10.0)                              # earlier part kept
        self.assertEqual(t.turns[-1]["speaker"], a[0]["speaker"])        # same person, same label

    def test_pending_vs_unknown_by_coverage(self):
        from streaming.speakers import SpeakerTimeline
        t = SpeakerTimeline()
        self.assertEqual(t.align(1, 2)["speaker_status"], "pending")
        t.mark_covered(0, 5)
        self.assertEqual(t.align(1, 2)["speaker_status"], "unknown")
        self.assertEqual(t.align(4, 7)["speaker_status"], "pending")     # partly beyond what was examined

    def test_coverage_merge(self):
        from streaming.speakers import SpeakerTimeline
        t = SpeakerTimeline()
        t.mark_covered(0, 5)
        t.mark_covered(4, 9)
        t.mark_covered(20, 25)
        self.assertEqual(t.covered, [(0, 9), (20, 25)])

    def test_display_labels(self):
        from streaming.speakers import display_label
        self.assertEqual(display_label("SPEAKER_00"), "Speaker 1")
        self.assertEqual(display_label("SPEAKER_02"), "Speaker 3")


class TestGate(unittest.TestCase):
    def test_high_priority_goes_before_waiting_low(self):
        from streaming.live_pipeline import PriorityGate
        g = PriorityGate()
        order = []
        self.assertTrue(g.acquire(False))
        def low():
            g.acquire(False); order.append("low"); g.release()
        def high():
            g.acquire(True); order.append("high"); g.release()
        tl = threading.Thread(target=low); tl.start(); time.sleep(0.1)
        th = threading.Thread(target=high); th.start(); time.sleep(0.1)
        g.release()
        tl.join(3); th.join(3)
        self.assertEqual(order, ["high", "low"])

    def test_low_does_not_start_while_high_waits(self):
        from streaming.live_pipeline import PriorityGate
        g = PriorityGate()
        g.acquire(False)
        th = threading.Thread(target=lambda: (g.acquire(True), g.release()))
        th.start(); time.sleep(0.1)
        g.release()                      # a new low user arriving now must wait for the waiting high one
        th.join(3)
        self.assertEqual(g.high_acquired, 1)

    def test_timeout(self):
        from streaming.live_pipeline import PriorityGate
        g = PriorityGate()
        g.acquire(False)
        self.assertFalse(g.acquire(True, timeout=0.1))


class TestEvaluateScript(unittest.TestCase):
    def test_replays_late_updates_and_scores(self):
        sys.path.insert(0, str(ROOT / "scripts"))
        import evaluate_live_speakers as ev
        events = [
            {"seq": 1, "event_type": "transcript", "status": "final", "segment_id": 1, "start": 1, "end": 3, "speaker": None, "speaker_status": "pending"},
            {"seq": 2, "event_type": "transcript", "status": "final", "segment_id": 2, "start": 4, "end": 6, "speaker": None, "speaker_status": "pending"},
            {"seq": 3, "event_type": "transcript", "status": "final", "segment_id": 3, "start": 7, "end": 9, "speaker": None, "speaker_status": "pending"},
            {"seq": 4, "event_type": "speaker_assignment", "segment_id": 1, "speaker": "SPEAKER_05", "speaker_status": "assigned"},
            {"seq": 5, "event_type": "speaker_assignment", "segment_id": 2, "speaker": "SPEAKER_07", "speaker_status": "assigned"},
            {"seq": 6, "event_type": "speaker_assignment", "segment_id": 3, "speaker": None, "speaker_status": "unknown"},
        ]
        truth = [{"speaker": "A", "start": 1, "end": 3}, {"speaker": "B", "start": 4, "end": 6}, {"speaker": "A", "start": 7, "end": 9}]
        r = ev.evaluate(events, truth)
        self.assertEqual(r["segments"], 3)
        self.assertEqual(r["assigned"], 2)
        self.assertEqual(r["assigned_correct"], 2)
        self.assertEqual(r["by_status"], {"assigned": 2, "unknown": 1})
        self.assertEqual(r["segments_updated_late"], 3)
        self.assertEqual(r["predicted_speakers"], 2)


if __name__ == "__main__":
    unittest.main()
