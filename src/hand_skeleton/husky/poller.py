from __future__ import annotations

import threading
from typing import Any

from huskylib import HuskyLensLibrary, algorthimsByteID

from ..types import HuskyEvent
from .port import BAUD_RATE

CLASSIFY = "ALGORITHM_OBJECT_CLASSIFICATION"
COLOR = "ALGORITHM_COLOR_RECOGNITION"
ALGORITHMS: tuple[str, ...] = tuple(algorthimsByteID)


class HuskyLensPoller:
    """HuskyLens PRO 시리얼 폴링 래퍼.

    시리얼 읽기는 0.5초 이상 블로킹될 수 있으므로 별도 스레드에서 폴링하고,
    카메라 루프는 latest()로 가장 최근 스냅샷만 가져간다.
    연결 실패나 분리 시에는 error를 기록하고 자동으로 재연결한다.
    """

    def __init__(
        self,
        port: str,
        algorithm: str | None = None,
        interval_s: float = 0.05,
        retry_s: float = 3.0,
    ) -> None:
        self._port = port
        self._algorithm = algorithm
        self._interval_s = interval_s
        self._retry_s = retry_s
        self._latest = HuskyEvent(error="connecting")
        self._stop = threading.Event()
        self._reselect = threading.Event()
        self._thread = threading.Thread(target=self._run, name="huskylens", daemon=True)
        self._thread.start()

    def latest(self) -> HuskyEvent:
        """가장 최근 스냅샷을 즉시 반환 (블로킹 없음)."""
        return self._latest

    def reselect_algorithm(self) -> None:
        """장치 모드가 바뀌었을 때 지정한 알고리즘으로 되돌리도록 폴링 스레드에 요청."""
        self._reselect.set()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=6.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            lens: HuskyLensLibrary | None = None
            try:
                lens = HuskyLensLibrary("SERIAL", self._port, speed=BAUD_RATE)
                if not lens.knock():
                    raise ConnectionError(f"no HuskyLens reply on {self._port}")
                self._select_algorithm(lens)
                self._poll(lens)
            except Exception as exc:  # 스레드가 죽지 않도록 모든 오류를 스냅샷에 기록
                self._latest = HuskyEvent(error=str(exc) or type(exc).__name__)
            finally:
                if lens is not None:
                    lens.huskylensSer.close()
            self._stop.wait(self._retry_s)

    def _select_algorithm(self, lens: HuskyLensLibrary) -> None:
        self._reselect.clear()
        if self._algorithm and not lens.algorthim(self._algorithm):
            raise ConnectionError(f"HuskyLens did not accept {self._algorithm}")

    def _poll(self, lens: HuskyLensLibrary) -> None:
        while not self._stop.is_set():
            if self._reselect.is_set():
                self._select_algorithm(lens)
            self._latest = self._read(lens)
            self._stop.wait(self._interval_s)

    def _read(self, lens: HuskyLensLibrary) -> HuskyEvent:
        while True:
            result = lens.requestAll()
            # huskylib는 읽기 실패와 "검출 없음" 모두 []를 반환한다.
            # 실패했을 때만 checkOnceAgain이 False로 남으므로 이를 구분에 사용한다.
            if not lens.checkOnceAgain:
                raise ConnectionError(f"HuskyLens stopped replying on {self._port}")
            if isinstance(result, list):
                return to_event(result)
            if self._stop.wait(self._interval_s):  # 늦게 온 명령 응답이면 다시 읽음
                return self._latest


def to_event(items: list[Any]) -> HuskyEvent:
    event = HuskyEvent()
    for item in items:
        if item.type == "BLOCK":
            event.blocks.append({"id": item.ID, "x": item.x, "y": item.y, "w": item.width, "h": item.height})
        else:
            event.arrows.append(
                {
                    "id": item.ID,
                    "x_tail": item.xTail,
                    "y_tail": item.yTail,
                    "x_head": item.xHead,
                    "y_head": item.yHead,
                }
            )
    return event
