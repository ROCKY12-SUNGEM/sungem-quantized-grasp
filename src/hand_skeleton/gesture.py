from __future__ import annotations

import math

Point3D = tuple[float, float, float]


def _dist2d(a: Point3D, b: Point3D) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# MediaPipe 제스처 모델 라벨 -> 프로젝트 제스처 이름
MODEL_GESTURES = {
    "Closed_Fist": "fist",
    "Open_Palm": "open_palm",
    "Pointing_Up": "pointing_up",
    "Thumb_Down": "thumbs_down",
    "Thumb_Up": "thumbs_up",
    "Victory": "victory",
    "ILoveYou": "i_love_you",
}


def _is_pinch(points: list[Point3D]) -> bool:
    # 엄지 끝(4) - 검지 끝(8) 거리 비율로 핀치 판별
    palm_scale = max(_dist2d(points[0], points[9]), 1e-4)
    return _dist2d(points[4], points[8]) / palm_scale < 0.28


def classify_gesture(points: list[Point3D]) -> str:
    """21점 정규화 좌표 기반의 단순 규칙 제스처 판별."""
    if len(points) != 21:
        return "none"

    wrist = points[0]
    if _is_pinch(points):
        return "pinch"

    # 검지(8), 중지(12), 약지(16), 새끼(20)의 손목 대비 펴짐 여부
    tip_ids = [8, 12, 16, 20]
    pip_ids = [6, 10, 14, 18]
    extended_count = sum(
        1 for tip, pip in zip(tip_ids, pip_ids) if _dist2d(wrist, points[tip]) > _dist2d(wrist, points[pip]) * 1.08
    )

    if extended_count >= 4:
        return "open_palm"
    if extended_count == 0:
        return "fist"
    return "none"


def resolve_gesture(label: str, score: float, points: list[Point3D]) -> tuple[str, float]:
    """모델 결과를 우선하고, 모델이 모르는 핀치만 규칙으로 보완. 규칙 판별은 점수가 없어 0.0."""
    if label in MODEL_GESTURES:
        return MODEL_GESTURES[label], score
    if _is_pinch(points):
        return "pinch", 0.0
    return "none", 0.0


def hand_keys(handedness: list[str]) -> list[str]:
    """같은 쪽 손이 둘 이상 검출되면 "Right", "Right#2"처럼 구분."""
    counts: dict[str, int] = {}
    keys = []
    for name in handedness:
        counts[name] = counts.get(name, 0) + 1
        keys.append(name if counts[name] == 1 else f"{name}#{counts[name]}")
    return keys


class GestureStabilizer:
    """새 제스처가 hold_frames 프레임 연속 유지될 때만 변경으로 인정."""

    def __init__(self, hold_frames: int = 3) -> None:
        self._hold_frames = max(1, hold_frames)
        self._stable: dict[str, str] = {}
        self._pending: dict[str, tuple[str, int]] = {}  # key -> (후보 제스처, 연속 프레임 수)

    def current(self, key: str) -> str:
        return self._stable.get(key, "none")

    def update(self, observed: dict[str, tuple[str, float]]) -> list[tuple[str, str, str, float]]:
        """프레임별 {손: (제스처, 점수)}를 받아 확정된 (손, 이전, 새 제스처, 점수) 목록을 반환."""
        changes = []
        # 화면에서 사라진 손은 "none"으로 관측된 것으로 처리
        for key in list(dict.fromkeys([*observed, *self._stable, *self._pending])):
            gesture, score = observed.get(key, ("none", 0.0))
            previous = self.current(key)
            if gesture == previous:
                self._pending.pop(key, None)
                continue
            candidate, count = self._pending.get(key, (gesture, 0))
            count = count + 1 if candidate == gesture else 1
            if count < self._hold_frames:
                self._pending[key] = (gesture, count)
                continue
            self._pending.pop(key, None)
            self._stable[key] = gesture
            changes.append((key, previous, gesture, score))
        return changes
