"""프로젝트 안의 고정 경로."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
HAND_SHAPE_PATH = ROOT_DIR / "config" / "hand_shape.json"
GESTURE_MODEL = ROOT_DIR / "models" / "gesture_recognizer.task"
LOG_DIR = ROOT_DIR / "logs"
MP_PYTHON = ROOT_DIR / ".venv-mp" / "bin" / "python"  # MediaPipe가 설치된 환경
