"""같은 순간의 MediaPipe와 HuskyLens 결과를 실제로 보여준 제스처와 비교해 정확도를 계산한다."""
from __future__ import annotations

from collections import Counter
from typing import Any

from .cascade import MIN_SCORE
from .types import Landmark21

CAMERAS = (("webcam", "MediaPipe"), ("husky", "HuskyLens"))
TOO_CLOSE = 0.85  # 화면 높이나 너비에서 손이 차지하는 비율


def framing_problem(truth: str, hands: list[Landmark21]) -> str | None:
    """손이 요청과 다르게 화면에 있으면 그 이유. 어떤 제스처로 인식했는지는 보지 않는다."""
    if truth == "none":
        return "hand in view" if hands else None
    if not hands:
        return "no hand"
    xs, ys = [point[0] for point in hands[0].points], [point[1] for point in hands[0].points]
    if not xs:
        return None
    if min(xs + ys) < 0 or max(xs + ys) > 1:
        return "cut off"
    if max(max(xs) - min(xs), max(ys) - min(ys)) > TOO_CLOSE:
        return "too close"
    return None


def as_arm_gesture(gesture: str, score: float, names: dict[int, str]) -> str:
    """팔이 쓰는 기준과 같게: 점수가 낮거나 쓰지 않는 제스처는 "none"."""
    return gesture if gesture in names.values() and score >= MIN_SCORE else "none"


def accuracy(rows: list[dict[str, Any]], camera: str) -> float | None:
    """제스처마다 같은 비중으로 평균한 정확도. 읽지 못한 결과(None)는 제외하며, 하나도 없으면 None."""
    rates = []
    for truth in dict.fromkeys(row["truth"] for row in rows):
        seen = [row[camera] for row in rows if row["truth"] == truth and row[camera] is not None]
        if seen:
            rates.append(seen.count(truth) / len(seen))
    return sum(rates) / len(rates) if rates else None


def report(rows: list[dict[str, Any]]) -> str:
    """Markdown 표로 만든 비교 결과."""
    lines = ["| Shown | Samples | MediaPipe | HuskyLens | MediaPipe mistakes | HuskyLens mistakes |", "|---|---|---|---|---|---|"]
    for truth in dict.fromkeys(row["truth"] for row in rows):
        group = [row for row in rows if row["truth"] == truth]
        rates, mistakes = [], []
        for camera, _ in CAMERAS:
            seen = [row[camera] for row in group if row[camera] is not None]
            rates.append(f"{seen.count(truth) / len(seen):.0%}" if seen else "no data")
            wrong = Counter(gesture for gesture in seen if gesture != truth)
            mistakes.append(", ".join(f"{name} {count}" for name, count in wrong.most_common()) or "-")
        lines.append(f"| {truth} | {len(group)} | {' | '.join(rates)} | {' | '.join(mistakes)} |")
    totals = [accuracy(rows, camera) for camera, _ in CAMERAS]
    lines.append(f"| **Average** | {len(rows)} | " + " | ".join("no data" if t is None else f"**{t:.0%}**" for t in totals) + " | | |")
    for camera, name in CAMERAS:
        missing = sum(row[camera] is None for row in rows)
        if missing:
            lines.append(f"\n{name} gave no usable reading in {missing} of {len(rows)} samples; those are left out.")
    problems = Counter(f"{row['truth']}: {row['framing']}" for row in rows if row.get("framing"))
    if problems:
        details = ", ".join(f"{name} {count}" for name, count in problems.most_common())
        lines.append(
            f"\nCheck the pictures: in {problems.total()} of {len(rows)} samples the hand looked missing, cut off, "
            f"too close, or in view when it should not be ({details}). They are included above."
        )
    return "\n".join(lines)
