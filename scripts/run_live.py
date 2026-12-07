
r"""Live listening CLI.

  python scripts\run_live.py --list-devices
  python scripts\run_live.py --device 1 --mode balanced          (Ctrl+C to stop)
  python scripts\run_live.py --file sample_audio\test11.wav --realtime   (simulated microphone)

Events are printed and saved as JSON lines in results\live\.
"""
from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from streaming.config import MODES, LiveConfig  # noqa: E402
from streaming.formatting import format_event_line  # noqa: E402
from streaming.live_pipeline import LivePipeline  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--device", help="input device index or name (see --list-devices)")
    ap.add_argument("--file", help="simulate a microphone with this recording")
    ap.add_argument(
        "--realtime",
        action="store_true",
        help="with --file: feed at real-time speed (drops are possible if too slow)",
    )
    ap.add_argument("--mode", default="balanced", choices=sorted(MODES))
    ap.add_argument("--duration", type=float, help="stop after this many seconds of audio")
    ap.add_argument("--disable-transcription", action="store_true")
    ap.add_argument("--disable-diarization", action="store_true")
    ap.add_argument("--disable-yamnet", action="store_true")
    ap.add_argument(
        "--noise-reduction",
        action="store_true",
        help="enable DeepFilterNet per utterance",
    )
    ap.add_argument("--no-partials", action="store_true")
    ap.add_argument(
        "--out",
        help="JSONL output path (default results/live/live_<time>.jsonl)",
    )
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    if args.list_devices:
        from streaming.sources import list_input_devices

        try:
            for d in list_input_devices():
                print(
                    f"[{d['index']}] {d['name']}  "
                    f"({d['channels']} ch, {d['default_sample_rate']} Hz)"
                    f"{'  <default>' if d['is_default'] else ''}"
                )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        return 0

    over = {
        "enable_transcription": not args.disable_transcription,
        "enable_diarization": (
            MODES[args.mode].get("enable_diarization", True)
            and not args.disable_diarization
        ),
        "enable_yamnet": not args.disable_yamnet,
    }

    if args.noise_reduction:
        over["enable_noise_reduction"] = True

    if args.no_partials:
        over["partial_interval_s"] = 0.0

    cfg = LiveConfig.for_mode(args.mode, **over)

    from streaming.live_adapters import build_real_adapters

    print(f"Loading models (mode={cfg.mode}) ...", flush=True)

    try:
        adapters = build_real_adapters(cfg)
    except Exception as exc:
        print(
            f"ERROR loading models: {type(exc).__name__}: {str(exc)[:300]}",
            file=sys.stderr,
        )
        return 3

    out_path = (
        Path(args.out)
        if args.out
        else ROOT
        / "results"
        / "live"
        / f"live_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fh = out_path.open("w", encoding="utf-8")
    lock = threading.Lock()

    def show(ev):
        with lock:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            fh.flush()

        line = format_event_line(ev)
        if line:
            print(line, flush=True)

    pipe = LivePipeline(adapters, cfg, on_event=show)
    pipe.start()

    try:
        if args.file:
            import soundfile as sf
            from streaming.sources import ArraySource

            data, sr = sf.read(args.file, dtype="float32")
            src = ArraySource(pipe, data, sr, realtime=args.realtime)
        else:
            from streaming.sources import MicrophoneSource

            dev = (
                int(args.device)
                if args.device and args.device.isdigit()
                else args.device
            )
            src = MicrophoneSource(pipe, device=dev)

        pipe.attach_source(src)
        src.start()

    except Exception as exc:
        print(
            f"ERROR starting input: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        pipe.stop(drain=False)
        fh.close()
        return 4

    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    print(
        "Listening. Press Ctrl+C to stop."
        if not args.file
        else "Processing file as a live stream...",
        flush=True,
    )

    last = 0.0

    while not stop.is_set():
        if args.file and src.finished.is_set():
            break

        if (
            args.duration
            and pipe.status()["audio_received_s"] >= args.duration
        ):
            break

        if time.monotonic() - last > 10:
            s = pipe.status()

            # Updated queue name: asr_final_jobs
            asr_queue_depth = s["queues"].get(
                "asr_final_jobs", {}
            ).get("depth", 0)

            print(
                f"  .. heard {s['audio_received_s']:.0f}s  "
                f"level {s['input_level_dbfs']} dBFS  "
                f"asr_queue {asr_queue_depth}  "
                f"dropped {s['dropped_chunks']}"
                f"{'  DEGRADED ' + ','.join(s['degraded_reasons']) if s['degraded'] else ''}",
                flush=True,
            )

            last = time.monotonic()

        time.sleep(0.2)

    print("Stopping ...", flush=True)

    status = pipe.stop(drain=True)

    with lock:
        fh.write(
            json.dumps(
                {"event_type": "final_status", **status},
                ensure_ascii=False,
            )
            + "\n"
        )
        fh.close()

    print(f"Saved: {out_path}")

    print(
        json.dumps(
            {
                k: status[k]
                for k in (
                    "audio_received_s",
                    "wall_elapsed_s",
                    "dropped_chunks",
                    "degraded",
                )
            }
        )
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
