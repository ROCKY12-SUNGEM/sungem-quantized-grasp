"""Check a new webcam: picture, speed, and whether each gesture is recognized. Run with .venv-mp."""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.cascade import MIN_SCORE
from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, parse_gesture_ids
from hand_skeleton.paths import LOG_DIR
from hand_skeleton.vision.frames import camera_name, find_camera, newest_frame, open_camera
from hand_skeleton.vision.mp_tracker import MediaPipeHandTracker

PASS_RATE = 0.8
TOO_DARK = 60
MIN_FPS = 20


def measure(cap: cv2.VideoCapture, tracker: MediaPipeHandTracker, seconds: float) -> Counter[str]:
    seen: Counter[str] = Counter()
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        frame = newest_frame(cap)
        hands = tracker.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(time.monotonic() * 1000))
        seen[hands[0].gesture if hands and hands[0].gesture_score >= MIN_SCORE else "none"] += 1
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=None, help="Webcam number (default: find it)")
    parser.add_argument("--picture-only", action="store_true", help="Skip the gesture test")
    args = parser.parse_args()
    try:
        index = find_camera() if args.camera is None else args.camera
        cap = open_camera(index)
    except (OSError, RuntimeError) as exc:
        print(exc, file=sys.stderr)
        return 1

    tracker = None
    try:
        for _ in range(30):  # 자동 노출과 초점이 맞을 때까지
            cap.grab()
        started = time.monotonic()
        for _ in range(30):
            cap.grab()
        fps = 30 / (time.monotonic() - started)
        frame = newest_frame(cap)
        picture = LOG_DIR / "webcam_check.jpg"
        picture.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(picture), frame)
        print(f"Webcam {index}: {camera_name(index)}, {frame.shape[1]}x{frame.shape[0]}, {fps:.0f} pictures per second")
        print(f"Saved a picture to {picture}")
        if frame.mean() < TOO_DARK:
            print("Warning: the picture is dark; add light in front of you")
        if fps < MIN_FPS:
            print("Warning: slow pictures, usually from low light; add light")
        if args.picture_only:
            return 0

        tracker = MediaPipeHandTracker()
        weak = []
        for name in (*parse_gesture_ids(DEFAULT_GESTURE_IDS).values(), "none"):
            what = "no hand at all" if name == "none" else f"'{name}'"
            input(f"\nShow {what}, press Enter, then keep still for 4 seconds... ")
            seen = measure(cap, tracker, 4)
            rate = seen[name] / max(1, seen.total())
            print(f"  {name}: {rate:.0%} correct {'(OK)' if rate >= PASS_RATE else f'(WEAK) {dict(seen)}'}")
            if rate < PASS_RATE:
                weak.append(name)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped before finishing.", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        cap.release()
        if tracker is not None:
            tracker.close()

    if weak:
        print(f"\nStill weak: {', '.join(weak)}. Try more light, a plain background, and 40-80 cm distance.")
        return 1
    print("\nAll good. Start the arm with: .venv-sim/bin/python scripts/run_arm_sim.py --webcam")
    return 0


if __name__ == "__main__":
    sys.exit(main())
