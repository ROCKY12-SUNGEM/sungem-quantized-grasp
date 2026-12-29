from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.console import say
from hand_skeleton.gesture import GestureStabilizer, hand_keys
from hand_skeleton.husky.poller import ALGORITHMS, HuskyLensPoller
from hand_skeleton.vision.frames import find_camera, open_camera, open_video
from hand_skeleton.vision.mp_tracker import MediaPipeHandTracker
from hand_skeleton.paths import GESTURE_MODEL
from hand_skeleton.types import HuskyEvent


def describe_husky(event: HuskyEvent) -> str:
    if event.error:
        return f"HuskyLens: {event.error}"
    ids = [item["id"] for item in event.blocks + event.arrows]
    return f"HuskyLens: blocks={len(event.blocks)} arrows={len(event.arrows)} ids={ids}"


def has_avx_support() -> bool:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.exists():
        return True
    flags = cpuinfo.read_text(encoding="utf-8", errors="ignore")
    return any(tok in flags for tok in (" avx ", " avx2 ", "\tavx", "avx\n"))


def camera_frames(cap: cv2.VideoCapture) -> Iterator[tuple[int, np.ndarray]]:
    """웹캠 프레임을 (경과 ms, BGR 프레임)으로 계속 반환."""
    t_start = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        yield int((time.monotonic() - t_start) * 1000), frame


def video_frames(cap: cv2.VideoCapture) -> Iterator[tuple[int, np.ndarray]]:
    """동영상 끝까지 (영상 시각 ms, BGR 프레임)을 반환."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield int(idx * 1000 / fps), frame
        idx += 1


def describe_change(key: str, previous: str, gesture: str, score: float) -> str:
    suffix = f" ({score:.2f})" if score > 0 else ""
    return f"{key}: {previous} -> {gesture}{suffix}"


def load_tracker(model_path: str, num_hands: int) -> MediaPipeHandTracker:
    if not mp.__version__.startswith("0.") and not has_avx_support():  # 1.x 빌드만 AVX가 필요함
        print(
            "[WARN] CPU lacks AVX (e.g., Celeron J4125); .venv-mp MediaPipe wheels may abort with SIGILL. "
            "Install the version in requirements-mp.txt instead.",
            file=sys.stderr,
        )
    try:
        return MediaPipeHandTracker(model_path=model_path, num_hands=num_hands)
    except Exception as exc:
        raise RuntimeError(
            f"MediaPipeHandTracker init failed ({exc}). Check model '{model_path}' or run scripts/setup_files.py."
        ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MediaPipe 21-point hand tracker")
    parser.add_argument("--camera", type=int, default=None, help="Webcam number (default: find it)")
    parser.add_argument("--input", type=Path, default=None, help="Photo or video file to use instead of the camera")
    parser.add_argument(
        "--hold-frames", type=int, default=3, help="Frames a gesture must hold before it is reported (photos use 1)"
    )
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument(
        "--model",
        type=str,
        default=str(GESTURE_MODEL),
        help="Path to gesture_recognizer.task",
    )
    parser.add_argument("--num-hands", type=int, default=1, help="Max hands to track (2 is much slower while only one hand is visible)")
    parser.add_argument("--headless", action="store_true", help="Skip GUI window output")
    parser.add_argument("--husky-port", type=str, default=None, help="HuskyLens serial port, e.g. /dev/ttyUSB0")
    parser.add_argument(
        "--husky-algorithm",
        choices=ALGORITHMS,
        default=None,
        help="Switch HuskyLens to this algorithm (default: keep its current mode)",
    )
    parser.add_argument(
        "--log-jsonl",
        type=Path,
        default=None,
        help="Optional JSONL log path, e.g. logs/mp_run.jsonl",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.input is not None and not args.input.is_file():
        sys.exit(f"Input file not found: {args.input}")
    cap: cv2.VideoCapture | None = None
    tracker: MediaPipeHandTracker | None = None
    husky: HuskyLensPoller | None = None
    log_fp: Any = None
    gui_active = not args.headless

    try:
        photo = cv2.imread(str(args.input)) if args.input is not None else None
        if photo is not None:
            frames: Iterator[tuple[int, np.ndarray]] = iter([(0, photo)])
        elif args.input is not None:
            cap = open_video(args.input)
            frames = video_frames(cap)
        else:
            cap = open_camera(find_camera() if args.camera is None else args.camera, args.width, args.height)
            frames = camera_frames(cap)
        stabilizer = GestureStabilizer(1 if photo is not None else args.hold_frames)
        previous_husky_text = ""
        tracker = load_tracker(args.model, args.num_hands)

        if args.husky_port:
            if Path(args.husky_port).exists():
                husky = HuskyLensPoller(args.husky_port, args.husky_algorithm)
            else:
                print(f"[WARN] HuskyLens port {args.husky_port} not found; continuing without serial.", file=sys.stderr)

        if args.log_jsonl is not None:
            args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            log_fp = args.log_jsonl.open("a", encoding="utf-8")

        for frame_idx, (now_ms, frame_bgr) in enumerate(frames, start=1):
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            hands = tracker.predict(frame_rgb, timestamp_ms=now_ms)
            keys = hand_keys([h.handedness for h in hands])
            changes = stabilizer.update({k: (h.gesture, h.gesture_score) for k, h in zip(keys, hands)})
            for change in changes:
                say(describe_change(*change))

            husky_event = husky.latest() if husky else None
            husky_text = describe_husky(husky_event) if husky_event else ""

            if log_fp is not None:
                payload = {
                    "ts_ms": now_ms,
                    "frame": frame_idx,
                    "hands": [
                        {
                            "handedness": h.handedness,
                            "confidence": float(h.confidence),
                            "gesture": h.gesture,
                            "gesture_score": h.gesture_score,
                            "stable_gesture": stabilizer.current(key),
                            "points": [[float(x), float(y), float(z)] for x, y, z in h.points],
                        }
                        for key, h in zip(keys, hands)
                    ],
                    "husky": None
                    if husky_event is None
                    else {
                        "error": husky_event.error,
                        "blocks": len(husky_event.blocks),
                        "arrows": len(husky_event.arrows),
                    },
                }
                log_fp.write(json.dumps(payload) + "\n")
                if frame_idx % 30 == 0:
                    log_fp.flush()

            h_px, w_px, _ = frame_bgr.shape
            for key, hand in zip(keys, hands):
                for x_n, y_n, _ in hand.points:
                    px = int(min(max(x_n * w_px, 0), w_px - 1))
                    py = int(min(max(y_n * h_px, 0), h_px - 1))
                    cv2.circle(frame_bgr, (px, py), 3, (0, 255, 0), -1)

                if gui_active:
                    wx = int(min(max(hand.points[0][0] * w_px, 0), w_px - 1))
                    wy = int(min(max(hand.points[0][1] * h_px, 0), h_px - 1))
                    cv2.putText(
                        frame_bgr,
                        f"{key} ({hand.confidence:.2f}) [{stabilizer.current(key)}]",
                        (wx, max(20, wy - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                    )

            if args.headless:
                if husky_text and husky_text != previous_husky_text:
                    say(husky_text)
                previous_husky_text = husky_text
            else:
                if husky_text:
                    # HuskyLens는 별도 카메라이므로 좌표를 겹쳐 그리지 않고 텍스트로만 표시
                    cv2.putText(
                        frame_bgr, husky_text, (10, h_px - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1
                    )
                cv2.imshow("MediaPipe Hand Skeleton", frame_bgr)
                if (cv2.waitKey(0 if photo is not None else 1) & 0xFF) == ord("q"):
                    break
    finally:
        if cap is not None:
            cap.release()
        if husky is not None:
            husky.close()
        if tracker is not None:
            tracker.close()
        if log_fp is not None:
            log_fp.close()
        if gui_active:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()