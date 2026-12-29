from __future__ import annotations

from pathlib import Path
from typing import Any

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from ..gesture import resolve_gesture
from ..paths import GESTURE_MODEL
from ..types import Landmark21


class MediaPipeHandTracker:
    """MediaPipe Gesture Recognizer 기반 21점 손 스켈레톤 + 제스처 추론기."""

    def __init__(
        self,
        model_path: str | None = None,
        num_hands: int = 1,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved_model = model_path or str(GESTURE_MODEL)
        if not Path(resolved_model).exists():
            raise FileNotFoundError(f"MediaPipe 모델 파일을 찾을 수 없습니다: {resolved_model}")

        base_options = mp_python.BaseOptions(model_asset_path=resolved_model)
        options = mp_vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._recognizer = mp_vision.GestureRecognizer.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def predict(self, frame_rgb: np.ndarray, timestamp_ms: int = 0) -> list[Landmark21]:
        """RGB 프레임에서 21점 손 랜드마크 목록을 반환."""
        # VIDEO 모드는 단조 증가 timestamp_ms를 요구하므로 역행/중복 시 보정
        safe_ts = timestamp_ms if timestamp_ms > self._last_timestamp_ms else self._last_timestamp_ms + 1
        self._last_timestamp_ms = safe_ts

        contiguous_rgb = np.ascontiguousarray(frame_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        detection = self._recognizer.recognize_for_video(mp_image, safe_ts)

        results: list[Landmark21] = []
        hand_lms_list: list[Any] = detection.hand_landmarks or []
        handedness_list: list[Any] = detection.handedness or []
        gestures_list: list[Any] = detection.gestures or []

        for idx, hand_lms in enumerate(hand_lms_list):
            points = [(float(lm.x), float(lm.y), float(lm.z)) for lm in hand_lms]
            if len(points) != 21:
                continue

            label = "Unknown"
            score = 0.0
            if idx < len(handedness_list) and len(handedness_list[idx]) > 0:
                top_cat = handedness_list[idx][0]
                label = str(getattr(top_cat, "category_name", None) or getattr(top_cat, "display_name", "Unknown"))
                score = float(getattr(top_cat, "score", 0.0))

            gesture_label, gesture_score = "None", 0.0
            if idx < len(gestures_list) and len(gestures_list[idx]) > 0:
                gesture_label = str(gestures_list[idx][0].category_name)
                gesture_score = float(gestures_list[idx][0].score)
            gesture, gesture_score = resolve_gesture(gesture_label, gesture_score, points)

            results.append(
                Landmark21(
                    points=points,
                    handedness=label,
                    confidence=score,
                    gesture=gesture,
                    gesture_score=gesture_score,
                )
            )

        return results

    def close(self) -> None:
        if self._recognizer is not None:
            self._recognizer.close()