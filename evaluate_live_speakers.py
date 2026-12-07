r"""Score speaker assignment of a live run against ground truth (for REAL-model runs).

  python scripts\evaluate_live_speakers.py --events results\live\live_<time>.jsonl --truth truth.json

truth.json: [{"speaker": "A", "start": 1.0, "end": 4.2}, {"speaker": "B", "start": 5.0, "end": 8.1}, ...]
(seconds on the recording's timeline; you annotate it by listening, e.g. with evaluation\annotator.html).

Replays the event stream the way a UI would: each final transcript, then every later
`speaker_assignment` update. Reports how many segments received a speaker, how many of those
agree with the truth (labels are mapped to true speakers by best overlap, since they are
anonymous), and how many stayed pending / unknown / overlap. It does not claim accuracy
beyond the annotated recording you give it.
"""
import argparse
import json
import sys
from collections import defaultdict
from typing import Any, Dict, List


def replay_final_state(events: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    finals: Dict[int, Dict[str, Any]] = {}
    updates: Dict[int, int] = defaultdict(int)
    for ev in sorted(events, key=lambda e: e.get("seq", 0)):
        if ev.get("event_type") == "transcript" and ev.get("status") == "final":
            finals[ev["segment_id"]] = dict(ev)
        elif ev.get("event_type") == "speaker_assignment" and ev["segment_id"] in finals:
            finals[ev["segment_id"]].update({k: ev[k] for k in ("speaker", "speaker_status") if k in ev})
            updates[ev["segment_id"]] += 1
    for sid, n in updates.items():
        finals[sid]["late_updates"] = n
    return finals


def true_speaker(start: float, end: float, truth: List[Dict[str, Any]], min_share: float = 0.5):
    per: Dict[str, float] = defaultdict(float)
    for t in truth:
        per[t["speaker"]] += max(0.0, min(end, t["end"]) - max(start, t["start"]))
    if not per:
        return None
    spk, ov = max(per.items(), key=lambda kv: kv[1])
    return spk if ov >= min_share * (end - start) else None


def evaluate(events: List[Dict[str, Any]], truth: List[Dict[str, Any]]) -> Dict[str, Any]:
    finals = replay_final_state(events)
    rows = []
    for f in finals.values():
        rows.append({"id": f["segment_id"], "pred": f.get("speaker"), "status": f.get("speaker_status"),
                     "true": true_speaker(f["start"], f["end"], truth), "late": f.get("late_updates", 0)})
    conf: Dict[tuple, int] = defaultdict(int)
    for r in rows:
        if r["pred"] and r["true"]:
            conf[(r["pred"], r["true"])] += 1
    mapping, used_t = {}, set()
    for (p, t), _ in sorted(conf.items(), key=lambda kv: -kv[1]):
        if p not in mapping and t not in used_t:
            mapping[p] = t
            used_t.add(t)
    assigned = [r for r in rows if r["pred"]]
    scored = [r for r in assigned if r["true"]]
    correct = sum(1 for r in scored if mapping.get(r["pred"]) == r["true"])
    by_status: Dict[str, int] = defaultdict(int)
    for r in rows:
        by_status[r["status"] or "none"] += 1
    return {"segments": len(rows), "assigned": len(assigned), "by_status": dict(by_status),
            "assigned_with_truth": len(scored), "assigned_correct": correct,
            "assigned_accuracy": round(correct / len(scored), 3) if scored else None,
            "predicted_speakers": len({r["pred"] for r in assigned}),
            "true_speakers": len({t["speaker"] for t in truth}),
            "label_mapping": mapping, "segments_updated_late": sum(1 for r in rows if r["late"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--truth", required=True)
    a = ap.parse_args(argv)
    with open(a.events, encoding="utf-8") as fh:
        events = [json.loads(l) for l in fh if l.strip()]
    with open(a.truth, encoding="utf-8") as fh:
        truth = json.load(fh)
    print(json.dumps(evaluate(events, truth), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
