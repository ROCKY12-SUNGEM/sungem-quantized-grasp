"""HuskyLens 시리얼 포트 찾기."""
from __future__ import annotations

import os
import sys
from pathlib import Path

MODE_RETRY_S = 3.0  # 모드 전환 명령을 다시 보내기까지의 최소 간격
BAUD_RATE = 9600


def find_port(dev: Path = Path("/dev")) -> str | None:
    """HuskyLens로 보이는 첫 USB 시리얼 장치. FTDI 어댑터를 먼저 찾는다."""
    found = [*sorted((dev / "serial" / "by-id").glob("*FTDI*")), *sorted(dev.glob("ttyUSB*"))]
    return str(found[0]) if found else None


DEFAULT_PORT = os.environ.get("HUSKYLENS_PORT") or os.environ.get("HUSKY_PORT") or find_port() or "/dev/ttyUSB0"


def resolve_serial_port(requested: str) -> str | None:
    """requested가 있으면 그대로, 없으면 찾은 장치를 반환. 아무것도 없으면 None."""
    if Path(requested).exists():
        return requested
    found = find_port()
    if found:
        print(f"Warning: {requested} not found; falling back to {found}", file=sys.stderr)
    return found
