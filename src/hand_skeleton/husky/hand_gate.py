"""색과 크기로 손이 있는지 먼저 확인한 뒤에만 제스처를 분류한다."""
from __future__ import annotations

import json
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .gestures import is_other_mode
from .poller import CLASSIFY, COLOR, HuskyLensPoller
from ..types import HuskyEvent

COLOR_ID = 1
_MARGIN = 0.25
_CHECK_MISSES = 3  # 재확인 때 이만큼 연속으로 안 보이면 손이 없다고 판단
_MODE_WAIT_S = 1.5  # 모드 전환 후 새 모드의 결과를 기다리는 최대 시간
_COLOR_RESEND_S = 10.0  # 대기 중 장치의 모드가 바뀌었을 때를 위한 재전송 간격


@dataclass(frozen=True)
class HandShape:
    """손으로 인정할 색 박스의 (최소, 최대) 너비, 높이, 너비/높이 비율."""

    w: tuple[float, float]
    h: tuple[float, float]
    aspect: tuple[float, float]

    def fits(self, w: float, h: float) -> bool:
        if h <= 0:
            return False
        checks = ((w, self.w), (h, self.h), (w / h, self.aspect))
        return all(low <= value <= high for value, (low, high) in checks)

    @classmethod
    def from_sizes(cls, sizes: Iterable[tuple[int, int]]) -> HandShape:
        sizes = [(w, h) for w, h in sizes if w > 0 and h > 0]

        def limits(values: Iterable[float]) -> tuple[float, float]:
            ordered = sorted(values)
            cut = len(ordered) // 20  # 양쪽 5%는 순간적인 오검출로 보고 제외
            return round(ordered[cut] * (1 - _MARGIN), 2), round(ordered[-1 - cut] * (1 + _MARGIN), 2)

        return cls(limits(w for w, _ in sizes), limits(h for _, h in sizes), limits(w / h for w, h in sizes))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> HandShape:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(tuple(data["w"]), tuple(data["h"]), tuple(data["aspect"]))


class GatedHuskyPoller(HuskyLensPoller):
    """손이 없으면 hand=False인 빈 스냅샷을, 손이 있으면 분류 결과를 내보낸다."""

    def __init__(
        self,
        port: str,
        shape: HandShape,
        enter_readings: int = 3,
        classify_s: float = 0.6,
        settle_s: float = 0.25,
        **kwargs: Any,
    ) -> None:
        self._shape = shape
        self._enter_readings = enter_readings
        self._classify_s = classify_s
        self._settle_s = settle_s
        super().__init__(port, COLOR, **kwargs)  # 여기서 스레드가 시작되므로 마지막에 호출

    def _poll(self, lens: Any) -> None:
        while not self._stop.is_set():
            self._wait_for_hand(lens)
            while not self._stop.is_set():
                self._classify(lens)
                if not self._hand_still_there(lens):
                    break

    def _set_mode(self, lens: Any, mode: str) -> float:
        if not lens.algorthim(mode):
            raise ConnectionError(f"HuskyLens did not accept {mode}")
        return time.monotonic()

    def _sees_hand(self, event: HuskyEvent) -> bool:
        return any(b["id"] == COLOR_ID and self._shape.fits(b["w"], b["h"]) for b in event.blocks)

    def _wait_for_hand(self, lens: Any) -> None:
        self._latest = HuskyEvent(hand=False)
        since = self._set_mode(lens, COLOR)
        streak = 0
        while not self._stop.is_set() and streak < self._enter_readings:
            event = self._read(lens)
            stale = bool(event.blocks) and not is_other_mode(event)  # 분류 모드의 박스
            streak = streak + 1 if not stale and self._sees_hand(event) else 0
            elapsed = time.monotonic() - since
            if elapsed > _COLOR_RESEND_S or (stale and elapsed > self._settle_s):
                since = self._set_mode(lens, COLOR)
            self._stop.wait(self._interval_s)

    def _classify(self, lens: Any) -> None:
        since = self._set_mode(lens, CLASSIFY)
        started: float | None = None
        while not self._stop.is_set():
            event = self._read(lens)
            now = time.monotonic()
            if event.blocks and not is_other_mode(event):
                started = started or now
            if started is None:  # 아직 색 모드의 결과가 남아 있음
                if now - since > _MODE_WAIT_S:
                    self._latest = HuskyEvent(hand=False)
                    return
            elif is_other_mode(event):  # 누군가 장치의 모드를 바꿈
                return
            else:
                event.hand = True
                self._latest = event
                if now - started >= self._classify_s:
                    return
            self._stop.wait(self._interval_s)

    def _hand_still_there(self, lens: Any) -> bool:
        since = self._set_mode(lens, COLOR)
        misses = 0
        while not self._stop.is_set() and misses < _CHECK_MISSES:
            event = self._read(lens)
            stale = bool(event.blocks) and not is_other_mode(event)
            if not stale and self._sees_hand(event):
                return True
            if time.monotonic() - since > self._settle_s:
                misses += 1
            self._stop.wait(self._interval_s)
        return False
