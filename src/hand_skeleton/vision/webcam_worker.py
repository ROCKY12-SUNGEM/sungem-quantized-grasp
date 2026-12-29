"""요청을 한 줄 받을 때마다 최신 프레임 한 장의 제스처를 JSON 한 줄로 답한다. .venv-mp에서 별도 프로세스로 실행.

--show이면 손을 표시한 화면도 띄운다. 요청 줄의 내용은 화면 위쪽에 표시된다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from hand_skeleton.types import Landmark21
from hand_skeleton.vision.frames import VideoClock, find_camera, newest_frame, open_camera
from hand_skeleton.vision.mp_tracker import MediaPipeHandTracker

WINDOW = "Webcam"
TEXT = (cv2.FONT_HERSHEY_SIMPLEX, 1.0)


def draw(frame: np.ndarray, hands: list[Landmark21], note: str) -> np.ndarray:
    """손 위치, 인식한 제스처, note를 그린 복사본을 반환."""
    picture = frame.copy()
    height, width = picture.shape[:2]
    for hand in hands:
        for x, y, _ in hand.points:
            cv2.circle(picture, (int(x * width), int(y * height)), 4, (0, 255, 0), -1)
    seen = f"Sees: {hands[0].gesture} {hands[0].gesture_score:.2f}" if hands else "Sees: no hand"
    for text, y in ((seen, 34), (note, 72)):
        cv2.putText(picture, text, (10, y), *TEXT, (0, 0, 0), 5)
        cv2.putText(picture, text, (10, y), *TEXT, (0, 255, 255), 2)
    return picture


def open_window() -> None:
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 400, 300)
    cv2.moveWindow(WINDOW, 70, 440)
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)


def open_source(camera: int | None, path: Path | None) -> tuple[Callable[[], np.ndarray], Callable[[], None]]:
    """(프레임 읽기, 닫기) 함수를 반환."""
    if path is None:
        cap = open_camera(find_camera() if camera is None else camera)
        return lambda: newest_frame(cap), cap.release
    photo = cv2.imread(str(path))
    if photo is not None:
        return lambda: photo, lambda: None
    video = VideoClock(path)
    return video.read, video.release


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    tracker = MediaPipeHandTracker()
    read = close = None
    if args.show:
        open_window()
    try:
        for note in sys.stdin:
            try:
                if read is None:
                    read, close = open_source(args.camera, args.input)
                frame = read()
                at = time.monotonic()
                hands = tracker.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(at * 1000))
                gesture, score = (hands[0].gesture, hands[0].gesture_score) if hands else ("none", 0.0)
                reply = {"gesture": gesture, "score": round(score, 3), "at": at}
            except (OSError, RuntimeError, cv2.error) as exc:  # 다음 요청 때 카메라를 다시 연다
                if close is not None:
                    close()
                read = close = None
                reply = {"error": str(exc)}
            print(json.dumps(reply), flush=True)
            if args.show:
                if "error" not in reply:
                    cv2.imshow(WINDOW, draw(frame, hands, note.strip()))
                cv2.waitKey(1)
    except KeyboardInterrupt:
        pass
    finally:
        if close is not None:
            close()
        tracker.close()


if __name__ == "__main__":
    main()
