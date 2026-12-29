from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

from ..gesture import classify_gesture
from ..types import Landmark21


class CoralHandTracker:
    """ai-edge-litert + libedgetpu.so.1 기반 Coral Edge TPU 손 랜드마크 추론기."""

    def __init__(
        self,
        model_path: str | None = None,
        num_hands: int = 2,
        delegate_path: str = "libedgetpu.so.1",
        score_threshold: float = 0.5,
    ) -> None:
        resolved_model = model_path or "models/hand_landmark_full_quant_edgetpu.tflite"
        if not Path(resolved_model).exists():
            raise FileNotFoundError(f"Edge TPU 모델 파일을 찾을 수 없습니다: {resolved_model}")

        self.num_hands = num_hands
        self.score_threshold = score_threshold

        self._interpreter = Interpreter(
            model_path=resolved_model,
            experimental_delegates=[load_delegate(delegate_path)],
        )
        self._interpreter.allocate_tensors()

        self._input_details: list[dict[str, Any]] = self._interpreter.get_input_details()
        self._output_details: list[dict[str, Any]] = self._interpreter.get_output_details()

        in0 = self._input_details[0]
        shape = in0["shape"]
        if len(shape) != 4:
            raise ValueError(f"지원하지 않는 입력 텐서 shape입니다: {shape}")

        self._in_height = int(shape[1])
        self._in_width = int(shape[2])
        self._in_dtype = in0["dtype"]
        q_params = in0.get("quantization_parameters", {})
        scales = q_params.get("scales", [])
        zero_points = q_params.get("zero_points", [])
        self._in_scale = float(scales[0]) if len(scales) > 0 else 0.0
        self._in_zero_point = int(zero_points[0]) if len(zero_points) > 0 else 0

    def _preprocess(self, frame_rgb: np.ndarray) -> np.ndarray:
        resized = cv2.resize(frame_rgb, (self._in_width, self._in_height), interpolation=cv2.INTER_LINEAR)
        batch = np.expand_dims(resized, axis=0)

        if self._in_dtype == np.uint8:
            return batch.astype(np.uint8)
        if self._in_dtype == np.int8:
            if self._in_scale > 0.0:
                scaled = (batch.astype(np.float32) / 255.0) / self._in_scale + self._in_zero_point
                return np.clip(np.round(scaled), -128, 127).astype(np.int8)
            return (batch.astype(np.int16) - 128).clip(-128, 127).astype(np.int8)

        return (batch.astype(np.float32) / 255.0)

    def _decode_landmarks(self, raw_out: np.ndarray, out_detail: dict[str, Any]) -> list[tuple[float, float, float]]:
        arr = raw_out.astype(np.float32)
        q_params = out_detail.get("quantization_parameters", {})
        scales = q_params.get("scales", [])
        zero_points = q_params.get("zero_points", [])
        if len(scales) > 0 and float(scales[0]) > 0.0:
            zp = float(zero_points[0]) if len(zero_points) > 0 else 0.0
            arr = (arr - zp) * float(scales[0])

        flat = arr.reshape(-1)
        if flat.size < 63:
            return []

        coords = flat[:63].reshape(21, 3)
        # 입력 해상도 픽셀 좌표로 나온 경우 [0.0, 1.0] 정규화 좌표로 변환
        max_xy = float(np.max(np.abs(coords[:, :2])))
        if max_xy > 1.5:
            coords[:, 0] = coords[:, 0] / float(self._in_width)
            coords[:, 1] = coords[:, 1] / float(self._in_height)
            coords[:, 2] = coords[:, 2] / float(self._in_width)

        return [(float(x), float(y), float(z)) for x, y, z in coords]

    def predict(self, frame_rgb: np.ndarray, timestamp_ms: int = 0) -> list[Landmark21]:
        """Coral Edge TPU로 21점 손 랜드마크를 추론해 Landmark21 리스트를 반환."""
        del timestamp_ms  # 정적 TFLite 인터프리터는 프레임 단위 추론 수행

        input_tensor = self._preprocess(frame_rgb)
        self._interpreter.set_tensor(self._input_details[0]["index"], input_tensor)
        self._interpreter.invoke()

        # 가장 큰 출력 텐서를 21x3 좌표 후보로 선택
        best_detail = max(self._output_details, key=lambda d: int(np.prod(d["shape"])))
        raw_output = self._interpreter.get_tensor(best_detail["index"])
        points = self._decode_landmarks(raw_output, best_detail)

        if not points:
            return []

        # 손 존재 신뢰도 텐서가 별도로 존재하는 경우 확인
        confidence = 1.0
        for det in self._output_details:
            if det["index"] == best_detail["index"]:
                continue
            numel = int(np.prod(det["shape"]))
            if numel == 1:
                val = float(self._interpreter.get_tensor(det["index"]).reshape(-1)[0])
                q_params = det.get("quantization_parameters", {})
                scales = q_params.get("scales", [])
                zero_points = q_params.get("zero_points", [])
                if len(scales) > 0 and float(scales[0]) > 0.0:
                    zp = float(zero_points[0]) if len(zero_points) > 0 else 0.0
                    val = (val - zp) * float(scales[0])
                confidence = float(np.clip(val, 0.0, 1.0))
                break

        if confidence < self.score_threshold:
            return []

        return [
            Landmark21(
                points=points,
                handedness="Unknown",
                confidence=confidence,
                gesture=classify_gesture(points),
            )
        ]

    def close(self) -> None:
        self._interpreter = None