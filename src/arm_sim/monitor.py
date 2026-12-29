"""제스처 분류 결과를 보여주는 별도 창. PyBullet 창과 충돌하지 않도록 다른 프로세스에서 실행한다."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # 창 프로세스로 직접 실행될 때
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hand_skeleton.cascade import HostAnswer
from hand_skeleton.husky.gestures import is_other_mode
from hand_skeleton.types import HuskyEvent

OTHER = "other"


class Readings:
    """최근 분류 결과를 집계해 창에 보낼 상태를 만든다."""

    def __init__(self, names: dict[int, str], window: int = 30) -> None:
        self._names = names
        self._recent: deque[str] = deque(maxlen=window)
        self._last: HuskyEvent | HostAnswer | None = None

    def update(self, event: HuskyEvent, gesture: str) -> dict[str, Any]:
        """event는 최신 스냅샷, gesture는 실제로 팔에 보내는 제스처."""
        seen = "-"
        if event.error:
            status = f"HuskyLens: {event.error}"
        elif event.hand is False:
            status = "No hand: not classifying"
        elif is_other_mode(event):
            status = "HuskyLens is in another mode"
        else:
            status = "Hand found: classifying" if event.hand else "Classifying (no hand check)"
            id_ = event.blocks[0]["id"] if event.blocks else 0
            name = self._names.get(id_)
            seen = f"ID {id_}: {name or 'not a taught gesture'}" if id_ else "nothing recognized"
            if event is not self._last:
                self._recent.append(name or OTHER)
        self._last = event
        return self._state(status, seen, gesture)

    def update_webcam(self, answer: HostAnswer | None, error: str | None, gesture: str) -> dict[str, Any]:
        """HuskyLens 없이 웹캠만 쓸 때의 상태. answer는 최신 웹캠 결과."""
        seen = "-"
        if answer is not None:
            seen = f"{answer.gesture} ({answer.score:.2f})" if answer.gesture != "none" else "nothing recognized"
            if answer != self._last:
                self._recent.append(answer.gesture if answer.gesture in self._names.values() else OTHER)
        self._last = answer
        return self._state(f"Webcam: {error or 'connected'}", seen, gesture)

    def _state(self, status: str, seen: str, gesture: str) -> dict[str, Any]:
        total = max(1, len(self._recent))
        shares = {name: self._recent.count(name) / total for name in (*self._names.values(), OTHER)}
        return {"status": status, "seen": seen, "arm": gesture, "shares": shares}


class MonitorFeed:
    """창 프로세스에 상태를 보낸다. 창이 닫히거나 멈춰도 시뮬레이터를 막지 않는다."""

    def __init__(self, command: list[str] | None = None) -> None:
        self.process = subprocess.Popen(
            command or [sys.executable, str(Path(__file__).resolve())], stdin=subprocess.PIPE, bufsize=0
        )
        self._pipe = self.process.stdin.fileno()
        os.set_blocking(self._pipe, False)

    def send(self, state: dict[str, Any]) -> None:
        try:
            os.write(self._pipe, json.dumps(state).encode() + b"\n")  # 4 KB 미만이라 나뉘지 않음
        except (BlockingIOError, BrokenPipeError):
            pass

    def close(self) -> None:
        self.process.stdin.close()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def show_window() -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("Gesture classification")
    root.geometry(f"340x500+{root.winfo_screenwidth() - 400}+40")
    root.attributes("-topmost", True)
    root.configure(padx=14, pady=10)

    def label(text: str = "", size: int = 11, **options: Any) -> tk.Label:
        item = tk.Label(root, text=text, font=("Sans", size), anchor="w", justify="left", wraplength=310, **options)
        item.pack(fill="x")
        return item

    status = label("Starting...", 11)
    label("Latest reading", 9, fg="#666")
    seen = label("-", 14)
    label("Sent to the arm", 9, fg="#666")
    arm = label("none", 20)
    label("Last 30 readings", 9, fg="#666")
    chart = tk.Frame(root, width=310, height=135)
    chart.pack(anchor="w")
    rows: dict[str, tuple[tk.Frame, tk.Label]] = {}
    label("Changes sent to the arm", 9, fg="#666")
    history = label("", 10)

    incoming: queue.SimpleQueue[str | None] = queue.SimpleQueue()

    def read_input() -> None:
        for line in sys.stdin:
            incoming.put(line)
        incoming.put(None)

    threading.Thread(target=read_input, daemon=True).start()
    changes: deque[str] = deque(maxlen=6)
    previous = [None]

    def refresh() -> None:
        state = None
        while not incoming.empty():
            line = incoming.get()
            if line is None:  # 시뮬레이터가 끝남
                root.destroy()
                return
            state = json.loads(line)
            if state["arm"] != previous[0]:
                previous[0] = state["arm"]
                changes.appendleft(f"{datetime.now():%H:%M:%S}  {state['arm']}")
        if state:
            status.config(text=state["status"], fg="#187a34" if state["seen"] != "-" else "#a04000")
            seen.config(text=state["seen"])
            arm.config(text=state["arm"])
            history.config(text="\n".join(changes))
            for name, share in state["shares"].items():
                if name not in rows:
                    y = 14 + len(rows) * 26
                    tk.Label(chart, text=name, font=("Sans", 10)).place(x=0, y=y, anchor="w")
                    rows[name] = (tk.Frame(chart, bg="#2f6fb5"), tk.Label(chart, font=("Sans", 10)))
                    rows[name][0].place(x=110, y=y, anchor="w", height=16)
                    rows[name][1].place(x=266, y=y, anchor="w")
                bar, percent = rows[name]
                bar.place(width=max(1, round(150 * share)))
                percent.config(text=f"{share:.0%}")
        root.after(50, refresh)

    refresh()
    root.mainloop()


if __name__ == "__main__":
    show_window()
