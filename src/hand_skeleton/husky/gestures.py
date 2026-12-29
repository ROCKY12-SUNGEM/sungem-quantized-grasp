from __future__ import annotations

from ..gesture import GestureStabilizer
from ..types import HuskyEvent

DEFAULT_GESTURE_IDS = "1=open_palm,2=fist,3=pointing_up,4=thumbs_down"
_KEY = "HuskyLens"


# 분류 모드는 항상 화면 중앙의 고정된 224x224 박스를 보낸다.
_CLASSIFICATION_BOX = (160, 112, 224, 224)


def is_other_mode(event: HuskyEvent) -> bool:
    """분류 모드가 아닌 다른 모드의 검출 결과이면 True (빈 결과로는 알 수 없음)."""
    boxes = [(b["x"], b["y"], b["w"], b["h"]) for b in event.blocks]
    return bool(event.arrows) or any(box != _CLASSIFICATION_BOX for box in boxes)


def parse_gesture_ids(text: str) -> dict[int, str]:
    """"1=open_palm,2=fist" 형식을 {학습 ID: 제스처 이름}으로 변환."""
    names: dict[int, str] = {}
    for part in text.split(","):
        id_text, _, name = part.partition("=")
        id_text, name = id_text.strip(), name.strip()
        if not id_text.isdecimal() or int(id_text) < 1 or not name:
            raise ValueError(f"expected ID=name with ID 1 or higher, got {part!r}")
        if int(id_text) in names:
            raise ValueError(f"ID {int(id_text)} is listed twice")
        names[int(id_text)] = name
    return names


def raw_gesture(event: HuskyEvent, names: dict[int, str]) -> str | None:
    """스냅샷 하나의 제스처. 배운 ID가 없으면 "none", 연결/손/모드 문제로 믿을 수 없으면 None."""
    if event.error or event.hand is False or is_other_mode(event):
        return None
    return next((names[b["id"]] for b in event.blocks if b["id"] in names), "none")


class HuskyGestures:
    """HuskyLens 스냅샷의 학습 ID를 안정화된 제스처로 변환."""

    def __init__(self, names: dict[int, str], hold_polls: int = 3) -> None:
        self._names = names
        self._hold_polls = hold_polls
        self._stabilizer = GestureStabilizer(hold_polls)
        self._last_event: HuskyEvent | None = None

    @property
    def current(self) -> str:
        return self._stabilizer.current(_KEY)

    def update(self, event: HuskyEvent) -> tuple[str, str] | None:
        """확정된 변경이 있으면 (이전, 새 제스처)를 반환."""
        if event is self._last_event:  # 새 폴링 결과가 아니면 유지 횟수에 넣지 않음
            return None
        self._last_event = event

        gesture = raw_gesture(event, self._names)
        if gesture is None:  # 마지막 제스처를 유지하지 않고 즉시 해제
            previous = self.current
            self._stabilizer = GestureStabilizer(self._hold_polls)
            return (previous, "none") if previous != "none" else None

        changes = self._stabilizer.update({_KEY: (gesture, 0.0)})
        return (changes[0][1], changes[0][2]) if changes else None
