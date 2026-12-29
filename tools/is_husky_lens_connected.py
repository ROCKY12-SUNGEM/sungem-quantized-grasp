"""Check that the HuskyLens answers, and print five readings."""
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1] / "src"  # huskylib.py가 있는 폴더
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from hand_skeleton.husky.port import BAUD_RATE, DEFAULT_PORT
from huskylib import HuskyLensLibrary

hl = HuskyLensLibrary("SERIAL", DEFAULT_PORT, speed=BAUD_RATE)
print("knock:", hl.knock())
for _ in range(5):
    print(hl.requestAll())
    time.sleep(0.2)
