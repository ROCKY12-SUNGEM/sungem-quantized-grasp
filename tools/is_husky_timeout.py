"""Send one knock at two speeds and print the raw replies."""
import sys
from pathlib import Path

import serial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.husky.port import DEFAULT_PORT

for baud in (9600, 115200):
    with serial.Serial(DEFAULT_PORT, baudrate=baud, timeout=0.5, write_timeout=0.5) as s:
        s.write(b"\x55\xAA\x11\x00\x2C\x3C")
        rx = s.read(32)
        print(baud, len(rx), rx.hex(" "))
