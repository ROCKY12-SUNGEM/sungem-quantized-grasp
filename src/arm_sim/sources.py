"""팔에 보낼 제스처를 읽는 곳: HuskyLens만, 웹캠만, 또는 둘 다."""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from arm_sim.monitor import Readings
from hand_skeleton.cascade import Cascade, HostAnswer
from hand_skeleton.console import say
from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, HuskyGestures, is_other_mode, parse_gesture_ids
from hand_skeleton.husky.hand_gate import GatedHuskyPoller, HandShape
from hand_skeleton.husky.poller import CLASSIFY, HuskyLensPoller
from hand_skeleton.husky.port import MODE_RETRY_S
from hand_skeleton.types import HuskyEvent
from hand_skeleton.vision.host_refiner import HostRefiner

HOLD_POLLS = 5  # 약 0.4초. 실제 실행에서 1초도 안 되는 오인식이 많았음


class HuskySource:
    """HuskyLens에서 안정화된 현재 제스처를 읽는다."""

    def __init__(self, port: str, shape: HandShape | None = None) -> None:
        self._gated = shape is not None
        self._poller = GatedHuskyPoller(port, shape) if shape else HuskyLensPoller(port, CLASSIFY)
        self._hand: bool | None = None
        self._names = parse_gesture_ids(DEFAULT_GESTURE_IDS)
        self._gestures = HuskyGestures(self._names, HOLD_POLLS)
        self._readings = Readings(self._names)
        self.state: dict[str, Any] = {}  # 모니터 창에 보여줄 내용
        self._last_fix = float("-inf")
        self._status: str | None = None

    def _next_event(self) -> HuskyEvent:
        event = self._poller.latest()
        status = event.error or "connected"
        if status != self._status:
            self._status = status
            say(f"HuskyLens: {status}")
        if event.hand is not None and event.hand != self._hand:
            self._hand = event.hand
            say("hand found" if event.hand else "no hand")
        if not self._gated and is_other_mode(event) and time.monotonic() - self._last_fix >= MODE_RETRY_S:
            self._last_fix = time.monotonic()
            say("HuskyLens is in another mode; switching back to Object Classification")
            self._poller.reselect_algorithm()
        return event

    def read(self) -> str:
        event = self._next_event()
        self._gestures.update(event)
        self.state = self._readings.update(event, self._gestures.current)
        return self._gestures.current

    def close(self) -> None:
        self._poller.close()


class DecisionLog:
    """웹캠 확인마다 결정을 JSON 한 줄로 저장한다. path가 None이면 아무것도 하지 않는다."""

    def __init__(self, path: Path | None) -> None:
        self._file = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    def write(self, cascade: Cascade, answer: HostAnswer, gesture: str) -> None:
        if self._file is None:
            return
        record = {
            "ts": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "husky": cascade.husky,
            "webcam": answer.gesture,
            "score": answer.score,
            "arm": gesture,
            "decided_by": cascade.decided_by,
        }
        self._file.write(json.dumps(record) + "\n")

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


class WebcamSource:
    """웹캠만으로 제스처를 정한다. 같은 결과가 연속 3장 나와야 팔이 움직이고, 다른 결과 한 장이면 멈춘다."""

    def __init__(
        self, camera: int | None = None, source: Path | None = None, log_path: Path | None = None, show: bool = False
    ) -> None:
        names = parse_gesture_ids(DEFAULT_GESTURE_IDS)
        self._cascade = Cascade(names)
        self._no_husky = HuskyEvent()
        self._readings = Readings(names)
        self._answer: HostAnswer | None = None
        self._status: str | None = None
        self._log = DecisionLog(log_path)
        self._refiner = HostRefiner(camera, source, show=show)
        self.state: dict[str, Any] = {}

    def read(self) -> str:
        answer, error = self._refiner.latest()
        status = error or "connected"
        if status != self._status:
            self._status = status
            say(f"Webcam: {status}")
        gesture = self._cascade.update(self._no_husky, answer, time.monotonic())
        self._refiner.request(0, f"Arm: {gesture}")  # 화면이 계속 움직이도록 쉬지 않고 확인
        if answer is not None and answer != self._answer:
            self._log.write(self._cascade, answer, gesture)
        self._answer = answer
        self.state = self._readings.update_webcam(answer, error, gesture)
        return gesture

    def close(self) -> None:
        stats = self._cascade.stats
        say(f"Webcam checks: {stats['checks']}, gesture changes: {stats['changes']}")
        self._refiner.close()
        self._log.close()


class CascadeSource(HuskySource):
    """HuskyLens가 먼저 추측하고, 웹캠이 확인한 제스처만 내보낸다."""

    def __init__(self, port: str, camera: int | None = None, source: Path | None = None, log_path: Path | None = None) -> None:
        super().__init__(port)
        self._cascade = Cascade(self._names)
        self._refiner = HostRefiner(camera, source)
        self._answer: HostAnswer | None = None
        self._webcam_status: str | None = None
        self._log = DecisionLog(log_path)

    def read(self) -> str:
        event = self._next_event()
        answer, error = self._refiner.latest()
        status = error or "connected"
        if status != self._webcam_status:
            self._webcam_status = status
            say(f"Webcam: {status}")
        gesture = self._cascade.update(event, answer, time.monotonic())
        self._refiner.request(self._cascade.check_interval)
        if answer is not None and answer != self._answer:
            self._log.write(self._cascade, answer, gesture)
        self._answer = answer

        self.state = self._readings.update(event, gesture)
        webcam = f"{answer.gesture} {answer.score:.2f}" if answer else status
        self.state["status"] += f"\nWebcam: {webcam}"
        return gesture

    def close(self) -> None:
        stats = self._cascade.stats
        say(
            f"Webcam checks: {stats['checks']}, agreed with HuskyLens: {stats['agreed']}, "
            f"overruled HuskyLens: {stats['overruled']}, gesture changes: {stats['changes']}"
        )
        self._refiner.close()
        super().close()
        self._log.close()
