"""웹캠 프로세스에 확인을 요청하고 최신 결과를 보관한다. OpenCV나 MediaPipe 없이 쓸 수 있다."""
from __future__ import annotations

import json
import subprocess
import threading
import time
from pathlib import Path

from ..cascade import HostAnswer
from ..paths import LOG_DIR, MP_PYTHON

WORKER = Path(__file__).with_name("webcam_worker.py")
WORKER_LOG = LOG_DIR / "webcam_worker.log"
RETRY_S = 2.0  # 오류나 종료 뒤 다시 시도할 때까지의 간격


class HostRefiner:
    """request()와 latest()는 기다리지 않으므로 시뮬레이터 루프를 막지 않는다."""

    def __init__(
        self,
        camera: int | None = None,
        source: Path | None = None,
        command: list[str] | None = None,
        show: bool = False,
    ) -> None:
        self._command = command or [str(MP_PYTHON), str(WORKER)]
        if camera is not None and command is None:
            self._command += ["--camera", str(camera)]
        if source is not None and command is None:
            self._command += ["--input", str(source)]
        if show and command is None:
            self._command.append("--show")
        self._lock = threading.Lock()
        self._answer: HostAnswer | None = None
        self._error: str | None = "starting"
        self._pending = False
        self._not_before = 0.0
        self._start()

    def _start(self) -> None:
        WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
        with WORKER_LOG.open("w") as log:
            self.process = subprocess.Popen(
                self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1
            )
        self._thread = threading.Thread(target=self._listen, args=(self.process,), daemon=True)
        self._thread.start()

    def _listen(self, process: subprocess.Popen) -> None:
        for line in process.stdout:
            try:
                reply = json.loads(line)
            except ValueError:  # 라이브러리가 stdout에 쓴 줄
                continue
            with self._lock:
                self._pending = False
                self._error = reply.get("error")
                if self._error:
                    self._answer = None
                    self._not_before = time.monotonic() + RETRY_S
                else:
                    self._answer = HostAnswer(reply["gesture"], reply["score"], reply["at"])
        with self._lock:
            self._answer = None
            self._error = f"webcam program stopped, see {WORKER_LOG}"
            self._not_before = time.monotonic() + RETRY_S

    def latest(self) -> tuple[HostAnswer | None, str | None]:
        """(최신 결과, 오류)."""
        with self._lock:
            return self._answer, self._error

    def request(self, interval: float, note: str = "") -> None:
        """지난 결과보다 interval초 이상 지났으면 새 확인을 요청. 이미 확인 중이면 무시. note는 웹캠 화면에 표시된다."""
        now = time.monotonic()
        with self._lock:
            if now < self._not_before or (self._answer and now - self._answer.at < interval):
                return
            stopped = not self._thread.is_alive()
            if self._pending and not stopped:
                return
            self._pending = True
        if stopped:
            self.process.wait()
            self._start()
        try:
            self.process.stdin.write(f"{note}\n")
        except (BrokenPipeError, ValueError):  # 종료는 _listen이 알린다
            pass

    def close(self) -> None:
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self._thread.join(timeout=1)
        self.process.stdout.close()
