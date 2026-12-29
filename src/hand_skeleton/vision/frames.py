"""웹캠, 동영상, 사진에서 프레임을 얻는다."""
from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

_FRESH_GRAB_S = 0.005  # 이보다 오래 걸린 grab은 버퍼가 아니라 새 프레임을 기다린 것
_MAX_BUFFERED = 8
_SYSFS = Path("/sys/class/video4linux")


def camera_name(index: int, sysfs: Path = _SYSFS) -> str:
    try:
        return (sysfs / f"video{index}" / "name").read_text().strip()
    except OSError:
        return "unknown"


def find_camera(sysfs: Path = _SYSFS) -> int:
    """첫 번째 웹캠의 번호. C920처럼 한 대가 장치 두 개로 보이면 영상을 보내는 쪽(index 0)을 고른다."""
    nodes = sorted(sysfs.glob("video*"), key=lambda node: int(node.name.removeprefix("video")))
    for node in nodes:
        if (node / "index").read_text().strip() == "0":
            return int(node.name.removeprefix("video"))
    raise FileNotFoundError("No webcam detected. Plug it straight into this computer and check that 'lsusb' lists it.")


def open_camera(index: int, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    dev_path = Path(f"/dev/video{index}")
    if sys.platform.startswith("linux"):
        if not dev_path.exists():
            raise FileNotFoundError(
                f"Missing V4L2 device {dev_path}. Plug in a USB UVC webcam and verify with 'ls -l /dev/video*'."
            )
        if not os.access(dev_path, os.R_OK | os.W_OK):
            raise PermissionError(
                f"No read/write permission on {dev_path}. Add user to 'video' group and re-login."
            )
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(index)

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # 압축 영상이라 여러 허브를 거쳐도 끊김이 적음
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open camera index {index} ({dev_path})")
    return cap


def open_video(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open {path} as a photo or video")
    return cap


def newest_frame(cap: cv2.VideoCapture) -> np.ndarray:
    """가끔만 읽어도 버퍼에 쌓인 옛 프레임이 아니라 지금 화면을 반환."""
    for _ in range(_MAX_BUFFERED):
        started = time.perf_counter()
        if not cap.grab():
            raise RuntimeError("the camera stopped sending pictures")
        if time.perf_counter() - started > _FRESH_GRAB_S:
            break
    ok, frame = cap.retrieve()
    if not ok:
        raise RuntimeError("the camera sent an unreadable picture")
    return frame


class VideoClock:
    """동영상을 실제 속도로 반복 재생하는 것처럼 현재 시각의 프레임을 반환 (웹캠 대신 시험용)."""

    def __init__(self, path: Path, now: Callable[[], float] = time.monotonic) -> None:
        self._path = path
        self._now = now
        self._cap = open_video(path)
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._start: float | None = None
        self._next = 0
        self._frame: np.ndarray | None = None

    def read(self) -> np.ndarray:
        if self._start is None:
            self._start = self._now()
        while self._frame is None or self._next <= (self._now() - self._start) * self._fps:
            ok, frame = self._cap.read()
            if ok:
                self._frame = frame
                self._next += 1
            elif self._next == 0:
                raise RuntimeError(f"{self._path} has no readable frames")
            else:
                self._cap.release()
                self._cap = open_video(self._path)
                self._start, self._next = self._now(), 0
        return self._frame

    def release(self) -> None:
        self._cap.release()
