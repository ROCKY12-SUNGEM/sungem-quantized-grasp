"""Passive UART sniffer for HuskyLens PRO (no Knock / no TX writes)."""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.husky.port import DEFAULT_PORT


def sniff_serial(port: str, baudrates: list[int], duration: float, interval: float = 0.25) -> None:
    for baud in baudrates:
        deadline = time.monotonic() + duration
        print(f"[SNIFF] port={port} baud={baud} duration={duration}s (no TX)", flush=True)
        try:
            with serial.Serial(port=port, baudrate=baud, timeout=0.1) as ser:
                ser.dtr = False
                ser.rts = False
                while time.monotonic() < deadline:
                    waiting = ser.in_waiting
                    chunk = ser.read(waiting if waiting > 0 else 64)
                    now = datetime.now().astimezone().strftime("%H:%M:%S.%f")[:-3]
                    flags = f"CTS={int(ser.cts)} DSR={int(ser.dsr)} CD={int(ser.cd)} RI={int(ser.ri)}"
                    if chunk:
                        ascii_view = "".join(chr(b) if 32 <= b < 127 else "." for b in chunk)
                        print(f"{now} [{baud}] {flags} len={len(chunk)} hex={chunk.hex(' ')} ascii={ascii_view!r}", flush=True)
                    else:
                        print(f"{now} [{baud}] {flags} waiting={waiting} rx=0", flush=True)
                    time.sleep(interval)
        except serial.SerialException as exc:
            print(f"[ERR] baud={baud}: {exc}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Passive pyserial sniffer (no write)")
    parser.add_argument("--port", default=DEFAULT_PORT, help="Serial device or /dev/serial/by-id path")
    parser.add_argument("--bauds", type=int, nargs="+", default=[9600, 115200], help="Baud rates to probe")
    parser.add_argument("--duration", type=float, default=3.0, help="Seconds to listen per baud rate")
    parser.add_argument("--interval", type=float, default=0.25, help="Poll interval in seconds")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sniff_serial(args.port, args.bauds, args.duration, args.interval)
