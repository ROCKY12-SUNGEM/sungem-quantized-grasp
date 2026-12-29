"""HuskyLens(빠른 1차)와 웹캠 MediaPipe(2차)를 합쳐 팔에 보낼 제스처를 정한다."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

from .husky.gestures import raw_gesture
from .types import HuskyEvent

HUSKY_STEADY = 5  # 연속으로 같은 결과여야 하는 횟수 (약 0.4초)
AGREE_CHECKS = 2  # HuskyLens와 같을 때 필요한 웹캠 연속 확인 횟수
ALONE_CHECKS = 3  # 웹캠만으로 정할 때 필요한 횟수
MIN_SCORE = 0.5
RECHECK_S = 0.5  # 결과가 확정된 뒤의 확인 간격
MAX_AGE_S = 1.2  # 이보다 오래된 웹캠 결과로는 팔을 움직이지 않음


@dataclass(frozen=True)
class HostAnswer:
    """웹캠 프레임 한 장의 결과. at은 촬영 시각(time.monotonic)."""

    gesture: str
    score: float
    at: float


class Cascade:
    """웹캠이 확인한 제스처만 내보낸다. 다른 결과가 하나라도 오면 즉시 "none"으로 멈춘다."""

    def __init__(self, names: dict[int, str]) -> None:
        self._names = names
        self._readings: deque[str | None] = deque(maxlen=HUSKY_STEADY)
        self._answer: HostAnswer | None = None
        self._seen = "none"
        self._streak = 0
        self._settled_for: tuple[str | None] | None = None  # 확정 당시의 HuskyLens 상태
        self.last_event: HuskyEvent | None = None
        self.current = "none"
        self.decided_by = "-"
        self.stats: Counter[str] = Counter()

    @property
    def husky(self) -> str | None:
        """HuskyLens의 안정된 제스처. 흔들리거나 None이거나 끊기면 None."""
        first = self._readings[0] if len(self._readings) == HUSKY_STEADY else None
        return first if first != "none" and all(r == first for r in self._readings) else None

    @property
    def check_interval(self) -> float:
        """다음 웹캠 확인까지 기다릴 시간. 확정 전이거나 HuskyLens 결과가 바뀌면 0."""
        return RECHECK_S if self._settled_for == (self.husky,) else 0.0

    def update(self, event: HuskyEvent, answer: HostAnswer | None, now: float) -> str:
        """answer는 가장 최근 웹캠 결과이며, 웹캠을 쓸 수 없으면 None."""
        if event is not self.last_event:
            self.last_event = event
            self._readings.append(raw_gesture(event, self._names))
        if answer is None or now - answer.at > MAX_AGE_S:
            self._streak = 0
            self._settled_for = None
            self._set("none", "-")
        elif answer != self._answer:
            self._judge(answer)
        self._answer = answer
        return self.current

    def _judge(self, answer: HostAnswer) -> None:
        known = answer.gesture in self._names.values() and answer.score >= MIN_SCORE
        seen = answer.gesture if known else "none"
        self._streak = self._streak + 1 if seen == self._seen else 1
        self._seen = seen
        agrees = seen == self.husky
        self.stats["checks"] += 1
        self.stats["agreed"] += agrees
        self.stats["overruled"] += self.husky is not None and not agrees

        settled = self._streak >= (AGREE_CHECKS if agrees else ALONE_CHECKS)
        self._settled_for = (self.husky,) if settled else None
        if settled:
            self._set(seen, "both" if agrees else "webcam")
        elif seen != self.current:
            self._set("none", "webcam")

    def _set(self, gesture: str, decided_by: str) -> None:
        if gesture != self.current:
            self.stats["changes"] += 1
            self.decided_by = decided_by
        self.current = gesture
