"""Knock with DTR and RTS low, to check the wiring and speed."""
import time
import sys
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.husky.port import DEFAULT_PORT
KNOCK = bytes([0x55, 0xAA, 0x11, 0x00, 0x2C, 0x3C])

for baud in (9600, 115200):
    try:
        with serial.Serial(DEFAULT_PORT, baudrate=baud, timeout=0.4, write_timeout=0.4) as s:
            s.dtr = False
            s.rts = False
            s.reset_input_buffer()
            s.reset_output_buffer()
            s.write(KNOCK)
            time.sleep(0.15)
            raw = s.read(64)
            print(f"baud={baud} len={len(raw)} hex={raw.hex(' ')}")
    except Exception as e:
        print(f"baud={baud} ERR={e}")
