"""Teach HuskyLens hand gestures step by step from the computer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import serial

from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, parse_gesture_ids
from hand_skeleton.husky.port import BAUD_RATE, DEFAULT_PORT, resolve_serial_port
from hand_skeleton.husky.teach import PASS_RATE, TeachError, teach, teach_hand
from hand_skeleton.paths import HAND_SHAPE_PATH
from huskylib import HuskyLensLibrary


def gesture_ids(text: str) -> dict[int, str]:
    try:
        names = parse_gesture_ids(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if sorted(names) != list(range(1, len(names) + 1)):
        raise argparse.ArgumentTypeError("IDs must run 1, 2, 3... without gaps")
    return dict(sorted(names.items()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=DEFAULT_PORT, help="HuskyLens serial port")
    parser.add_argument(
        "--gestures",
        type=gesture_ids,
        default=DEFAULT_GESTURE_IDS,
        metavar="ID=NAME,...",
        help="Gestures to teach (default: %(default)s)",
    )
    parser.add_argument(
        "--hand", action="store_true", help="Teach your skin color and hand size instead (needed by run_arm_sim.py)"
    )
    parser.add_argument("--samples", type=int, default=15, help="Samples per gesture")
    parser.add_argument(
        "--from", dest="start_id", type=int, default=1, metavar="ID", help="Resume at this ID, keeping earlier gestures"
    )
    args = parser.parse_args()
    if not 1 <= args.start_id <= len(args.gestures):
        parser.error(f"--from must be 1 to {len(args.gestures)}")
    if args.samples < 1:
        parser.error("--samples must be 1 or more")
    return args


def main() -> int:
    args = parse_args()
    port = resolve_serial_port(args.port)
    if port is None:
        print(f"HuskyLens port {args.port} not found", file=sys.stderr)
        return 1

    lens: HuskyLensLibrary | None = None
    try:
        print("Connecting to HuskyLens...", flush=True)
        lens = HuskyLensLibrary("SERIAL", port, speed=BAUD_RATE)
        if not lens.knock():
            raise TeachError(f"no HuskyLens reply on {port}")
        if args.hand:
            teach_hand(lens, args.gestures.values()).save(HAND_SHAPE_PATH)
            print(f"\nDone. Hand limits saved to {HAND_SHAPE_PATH}")
            return 0
        results = teach(lens, args.gestures, samples=args.samples, start_id=args.start_id)
    except (TeachError, serial.SerialException) as exc:
        print(f"\n{exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nStopped before finishing.", file=sys.stderr)
        return 1
    finally:
        if lens is not None:
            lens.huskylensSer.close()

    weak = [name for name, rate in results.items() if rate < PASS_RATE]
    print(f"\nDone. Still weak: {', '.join(weak)}" if weak else "\nDone. All gestures passed.")
    print("Run them with: .venv-mp/bin/python scripts/run_husky.py --gestures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
