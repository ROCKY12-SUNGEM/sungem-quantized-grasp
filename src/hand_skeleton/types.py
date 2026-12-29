
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class Landmark21:
    """단일 21점 손 스켈레톤 좌표 묶음 (정규화 좌표 x, y in [0, 1], 상대 깊이 z)."""

    points: list[tuple[float, float, float]]  # 길이 21: [(x, y, z), ...]
    handedness: str = "Unknown"  # "Left" | "Right" | "Unknown"
    confidence: float = 0.0
    gesture: str = "none"  # "none" | "open_palm" | "fist" | "pinch" 등
    gesture_score: float = 0.0  # 제스처 모델 점수 (규칙 기반 판별은 0.0)

    def to_compact_list(self) -> list[dict[str, float]]:
        return [
            {
                "x": round(float(pt[0]), 6),
                "y": round(float(pt[1]), 6),
                "z": round(float(pt[2]), 6),
            }
            for pt in self.points
        ]


@dataclass(slots=True)
class HuskyEvent:
    """HuskyLens PRO 블록/화살표 폴링 스냅샷."""

    blocks: list[dict[str, Any]] = field(default_factory=list)
    arrows: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    hand: bool | None = None  # 손 확인 결과. 확인하지 않으면 None


@dataclass(slots=True)
class VisionLogRecord:
    """JSONL 한 줄에 기록되는 통합 프레임 레코드."""

    ts_iso: str
    ts_ms: int
    backend: str  # "mp" | "coral"
    frame_idx: int
    hands: list[dict[str, Any]] = field(default_factory=list)
    husky: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)