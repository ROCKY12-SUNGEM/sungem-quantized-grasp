"""Show and log HuskyLens detections over USB serial (no webcam needed)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.console import say
from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, HuskyGestures, is_other_mode, parse_gesture_ids
from hand_skeleton.husky.poller import ALGORITHMS, CLASSIFY, HuskyLensPoller
from hand_skeleton.husky.port import DEFAULT_PORT, MODE_RETRY_S, resolve_serial_port
from hand_skeleton.types import HuskyEvent


def describe(event: HuskyEvent) -> str:
    if event.error:
        return event.error
    parts = [f"block id={b['id']} center=({b['x']},{b['y']}) size={b['w']}x{b['h']}" for b in event.blocks]
    parts += [
        f"arrow id={a['id']} ({a['x_tail']},{a['y_tail']})->({a['x_head']},{a['y_head']})" for a in event.arrows
    ]
    return " | ".join(parts) or "nothing detected"


def gesture_ids(text: str) -> dict[int, str]:
    try:
        return parse_gesture_ids(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Show and log HuskyLens detections (no webcam needed)")
    parser.add_argument("--port", default=DEFAULT_PORT, help="HuskyLens serial port")
    parser.add_argument(
        "--algorithm",
        choices=ALGORITHMS,
        default=None,
        help="Switch HuskyLens to this algorithm (default: keep its current mode)",
    )
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional JSONL log path (appended)")
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds")
    parser.add_argument(
        "--gestures",
        type=gesture_ids,
        nargs="?",
        const=DEFAULT_GESTURE_IDS,
        default=None,
        metavar="ID=NAME,...",
        help=f"Report learned IDs as hand gestures, using Object Classification mode (IDs: {DEFAULT_GESTURE_IDS})",
    )
    parser.add_argument("--hold-polls", type=int, default=3, help="Readings a gesture must hold before it is reported")
    args = parser.parse_args()
    if args.gestures:
        if args.algorithm not in (None, CLASSIFY):
            parser.error(f"--gestures needs {CLASSIFY}, not {args.algorithm}")
        args.algorithm = CLASSIFY
    return args


def main() -> int:
    args = parse_args()
    resolved_port = resolve_serial_port(args.port)
    if resolved_port is None:
        print(
            f"HuskyLens port {args.port} not found; check 'ls -l /dev/ttyUSB* /dev/serial/by-id/'.",
            file=sys.stderr,
        )
        return 1

    log_fp: Any = None
    if args.log_jsonl is not None:
        args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        log_fp = args.log_jsonl.open("a", encoding="utf-8")

    husky = HuskyLensPoller(resolved_port, args.algorithm)
    start = time.monotonic()
    gestures = HuskyGestures(args.gestures, args.hold_polls) if args.gestures else None
    previous: HuskyEvent | None = None
    connected = False
    was_connected = False
    last_mode_fix = float("-inf")
    print(f"Using serial port: {resolved_port} (Press Ctrl+C to stop.)", flush=True)
    try:
        while args.duration is None or time.monotonic() - start < args.duration:
            event = husky.latest()
            change = gestures.update(event) if gestures else None
            if change:
                say(f"{change[0]} -> {change[1]}")
            if gestures and is_other_mode(event) and time.monotonic() - last_mode_fix >= MODE_RETRY_S:
                last_mode_fix = time.monotonic()
                say("HuskyLens is in another mode; switching back to Object Classification")
                husky.reselect_algorithm()
            # 결과가 바뀔 때만 출력/기록해 같은 내용이 반복되지 않게 한다.
            if event != previous or change:
                previous = event
                connected = connected or event.error is None
                now = datetime.now().astimezone()
                if gestures is None or event.error:
                    say(describe(event))
                elif not was_connected:
                    say("connected, watching for gestures")
                was_connected = event.error is None
                if log_fp is not None:
                    record = {
                        "ts": now.isoformat(timespec="milliseconds"),
                        "port": resolved_port,
                        "error": event.error,
                        "blocks": event.blocks,
                        "arrows": event.arrows,
                    }
                    if gestures is not None:
                        record["gesture"] = gestures.current
                    log_fp.write(json.dumps(record) + "\n")
                    log_fp.flush()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        husky.close()
        if log_fp is not None:
            log_fp.close()
    return 0 if connected else 1


if __name__ == "__main__":
    sys.exit(main())