"""Compare MediaPipe and HuskyLens accuracy on the same hand. Run with .venv-mp.

A window tells you which gesture to show. Point both cameras at that hand
and press SPACE with your other hand when you are ready.
Pictures that MediaPipe got wrong are saved on this computer, beside the log.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.compare import as_arm_gesture, framing_problem, report
from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, is_other_mode, parse_gesture_ids, raw_gesture
from hand_skeleton.husky.poller import CLASSIFY, HuskyLensPoller
from hand_skeleton.husky.port import DEFAULT_PORT
from hand_skeleton.paths import LOG_DIR, ROOT_DIR
from hand_skeleton.types import HuskyEvent
from hand_skeleton.vision.mp_tracker import MediaPipeHandTracker
from hand_skeleton.vision.webcam_worker import open_source

WINDOW = "Compare cameras"
NAMES = parse_gesture_ids(DEFAULT_GESTURE_IDS)
PROMPTS = {"none": "HAND OUT OF VIEW", "open_palm": "OPEN PALM", "fist": "FIST", "pointing_up": "POINTING UP", "thumbs_down": "THUMBS DOWN"}
# 예시 사진과 손 부분 (위, 아래, 왼쪽, 오른쪽)
EXAMPLES = {
    "open_palm": (0, 382, 0, 360),
    "fist": (40, 354, 60, 300),
    "pointing_up": (10, 200, 255, 395),
    "thumbs_down": (180, 640, 0, 427),
}
WARNINGS = {
    "no hand": "No hand found: move it into the picture, not too close",
    "cut off": "Your hand is partly outside the picture",
    "too close": "Too close: move your hand back",
    "hand in view": "Take your hand out of the picture",
}
SPACE = ord(" ")


class Quit(Exception):
    pass


class PictureFolder:
    """틀린 웹캠 사진을 저장한다. 폴더는 첫 사진을 저장할 때 만든다."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.count = 0

    def __call__(self, frame: np.ndarray, truth: str, seen: str) -> str:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count += 1
        name = f"{self.count:03d}_{truth}_seen_{seen}.jpg"
        if not cv2.imwrite(str(self.folder / name), frame):
            raise OSError(f"could not save {self.folder / name}")
        return name


def load_examples() -> dict[str, np.ndarray]:
    """제스처마다 높이 150의 예시 사진."""
    pictures = {}
    for name, (top, bottom, left, right) in EXAMPLES.items():
        photo = cv2.imread(str(ROOT_DIR / "test" / "images" / f"{name}.jpg"))
        if photo is None:
            raise OSError(f"example picture for {name} not found in test/images")
        photo = photo[top:bottom, left:right]
        pictures[name] = cv2.resize(photo, (round(150 * photo.shape[1] / photo.shape[0]), 150))
    return pictures


def show(
    frame: np.ndarray,
    title: str,
    detail: str,
    recording: bool = False,
    warning: str | None = None,
    example: np.ndarray | None = None,
) -> int:
    """안내를 그려 보여주고 눌린 키를 반환. 결과에 맞춰 손 모양을 고치지 않도록 인식 결과는 표시하지 않는다."""
    picture = frame.copy()
    cv2.rectangle(picture, (0, 0), (picture.shape[1], 90), (0, 110, 0) if recording else (60, 60, 60), -1)
    cv2.putText(picture, title, (12, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
    cv2.putText(picture, detail, (12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    height, width = picture.shape[:2]
    if example is not None:
        h, w = example.shape[:2]
        picture[96 : 96 + h, width - w - 6 : width - 6] = example
    if warning:
        cv2.rectangle(picture, (0, height - 40), (width, height), (0, 0, 190), -1)
        cv2.putText(picture, WARNINGS[warning], (12, height - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imshow(WINDOW, picture)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        raise Quit
    return key


def plan(rounds: int) -> list[str]:
    """라운드마다 순서를 섞는다. 같은 제스처가 이어지지 않게 한다."""
    order: list[str] = []
    for _ in range(rounds):
        step = random.sample(list(PROMPTS), len(PROMPTS))
        if order and step[0] == order[-1]:
            step.reverse()
        order += step
    return order


def record(
    steps: list[str],
    read: Callable[[], np.ndarray],
    predict: Callable[[np.ndarray, int], list],
    husky: Callable[[], HuskyEvent],
    get_ready_s: float | None,
    hold_s: float,
    display: Callable[..., Any] = show,
    keep: Callable[[np.ndarray, str, str], str] | None = None,
    examples: dict[str, np.ndarray] | None = None,
    settle_s: float = 0.5,
) -> Iterator[dict[str, Any]]:
    """단계마다 준비를 기다린 뒤 웹캠 사진 한 장당 한 줄씩 두 카메라의 결과를 만든다.

    get_ready_s가 None이면 스페이스 키를 기다리고, 누른 뒤 settle_s초 후에 시작한다.
    keep은 웹캠이 틀린 사진을 저장하고 파일 이름을 반환한다.
    """

    def look(frame: np.ndarray) -> list:
        return predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(time.monotonic() * 1000))

    for number, truth in enumerate(steps, start=1):
        title = f"Show: {PROMPTS[truth]}"
        example = (examples or {}).get(truth)
        start = None if get_ready_s is None else time.monotonic() + get_ready_s
        while start is None or time.monotonic() < start:
            frame = read()
            problem = framing_problem(truth, look(frame))
            detail = "SPACE when ready, q: quit" if start is None else "get ready..."
            key = display(
                frame, title, f"{number}/{len(steps)}  {detail}", recording=False, warning=problem, example=example
            )
            if start is None and key == SPACE:
                start = time.monotonic() + settle_s
        while time.monotonic() < start + hold_s:
            frame = read()
            event = husky()  # 웹캠 사진과 같은 시점의 결과
            hands = look(frame)
            problem = framing_problem(truth, hands)
            seen, score = (hands[0].gesture, hands[0].gesture_score) if hands else ("none", 0.0)
            display(
                frame, title, f"{number}/{len(steps)}  RECORDING - hold still",
                recording=True, warning=problem, example=example,
            )
            webcam, lens = as_arm_gesture(seen, score, NAMES), raw_gesture(event, NAMES)
            yield {
                "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "step": number,
                "truth": truth,
                "webcam": webcam,
                "webcam_raw": seen,
                "webcam_score": round(float(score), 3),
                "webcam_correct": webcam == truth,
                "hand_found": bool(hands),
                "framing": problem,
                "handedness": hands[0].handedness if hands else None,
                "points": [[round(float(v), 5) for v in point] for point in hands[0].points] if hands else [],
                "picture": keep(frame, truth, seen) if keep and webcam != truth else None,
                "husky": lens,
                "husky_id": event.blocks[0]["id"] if event.blocks else None,
                "husky_error": event.error,
                "husky_correct": None if lens is None else lens == truth,
            }


def wait_for_husky(poller: HuskyLensPoller, seconds: float = 12) -> str | None:
    """분류 결과를 읽을 수 있을 때까지 기다린다. 안 되면 이유를 반환."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        event = poller.latest()
        if event.error is None and not is_other_mode(event):
            return None
        time.sleep(0.1)
    return poller.latest().error or "it is not in Object Classification mode"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=DEFAULT_PORT, help="HuskyLens serial port")
    parser.add_argument("--camera", type=int, default=None, help="Webcam number (default: find it)")
    parser.add_argument("--webcam-input", type=Path, help="Video or photo to use instead of the webcam")
    parser.add_argument("--rounds", type=int, default=2, help="How many times to show each gesture")
    parser.add_argument("--timer", type=float, help="Start each step after this many seconds instead of SPACE")
    parser.add_argument("--hold", type=float, default=4.0, help="Seconds to record each gesture")
    parser.add_argument("--report", type=Path, help="Only show the results of an earlier log")
    args = parser.parse_args()
    if args.report:
        print(report([json.loads(line) for line in args.report.read_text().splitlines()]))
        return 0

    poller = HuskyLensPoller(args.port, CLASSIFY)
    tracker = close = None
    rows: list[dict[str, Any]] = []
    log = LOG_DIR / f"compare_{datetime.now():%Y-%m-%d_%H%M%S}.jsonl"
    pictures = PictureFolder(log.with_suffix(""))
    try:
        examples = load_examples()
        if problem := wait_for_husky(poller):
            print(f"HuskyLens is not ready: {problem}", file=sys.stderr)
            return 1
        read, close = open_source(args.camera, args.webcam_input)
        tracker = MediaPipeHandTracker()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 800, 600)
        LOG_DIR.mkdir(exist_ok=True)
        with log.open("w", encoding="utf-8") as file:
            steps = record(
                plan(args.rounds), read, tracker.predict, poller.latest, args.timer, args.hold,
                keep=pictures, examples=examples,
            )
            for row in steps:
                rows.append(row)
                file.write(json.dumps(row) + "\n")
    except (Quit, KeyboardInterrupt):
        print("Stopped before finishing." + (" The results below are incomplete." if rows else ""))
    except (OSError, RuntimeError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        poller.close()
        if close is not None:
            close()
        if tracker is not None:
            tracker.close()
        cv2.destroyAllWindows()
    if not rows:
        return 1
    text = report(rows)
    log.with_suffix(".md").write_text(f"# MediaPipe and HuskyLens, {datetime.now():%Y-%m-%d %H:%M}\n\n{text}\n", encoding="utf-8")
    print(f"\n{text}\n\nEvery sample: {log}\nThis table: {log.with_suffix('.md')}")
    if pictures.count:
        print(f"{pictures.count} pictures MediaPipe got wrong: {pictures.folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
