"""Download the model, test pictures and HuskyLens library that are not stored in this repository.

Run once with .venv-mp. Every download is checked against a known SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
GOOGLE = "https://storage.googleapis.com"
HUSKY = "https://raw.githubusercontent.com/HuskyLens/HUSKYLENSPython/268650c5388e18693a19a5ab7df580293ccf1001"
SAMPLES = f"{GOOGLE}/mediapipe-tasks/gesture_recognizer"
HANDS = "test/images/left_hands.jpg"
FILES = {
    "models/gesture_recognizer.task": (
        f"{GOOGLE}/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
        "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
    ),
    "src/huskylib.py": (
        f"{HUSKY}/HUSKYLENS/huskylib.py",
        "6e711e79911ba74f12ec6494e59eec92147888f8848fd1ea15cb66b7149ab7d2",
    ),
    "test/images/fist.jpg": (
        f"{GOOGLE}/mediapipe-assets/fist.jpg",
        "43fa1cabf3f90d574accc9a56986e2ee48638ce59fc65af1846487f73bb2ef24",
    ),
    HANDS: (
        f"{GOOGLE}/mediapipe-assets/left_hands.jpg",
        "240c082e80128ff1ca8a83ce645e2ba4d8bc30f0967b7991cf5fa375bab489e1",
    ),
    "test/images/pointing_up.jpg": (
        f"{SAMPLES}/pointing_up.jpg",
        "f4a701316b63dd8fa56e622f2b3042766369ccc189f0d89513f803cd985b993b",
    ),
    "test/images/thumbs_down.jpg": (
        f"{SAMPLES}/thumbs_down.jpg",
        "080b589bf3b91ba10cc6c03645be3b5b491a8ca8c8f7d65b5f32c563ae266af9",
    ),
    "test/images/thumbs_up.jpg": (
        f"{SAMPLES}/thumbs_up.jpg",
        "2aee0e3a69ba5f0d3287597e61d265f4f3ac2a44ccec198dddd2639b0c8ef7ba",
    ),
    "test/images/victory.jpg": (
        f"{SAMPLES}/victory.jpg",
        "6ac265f3ace6a6c4ac4a9079b63fcce4ab6517272afb1e430857f55ef324fde6",
    ),
}


def main() -> int:
    for name, (url, expected) in FILES.items():
        target = ROOT / name
        if target.exists():
            print(f"Already there: {name}")
            continue
        with urllib.request.urlopen(url, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            print(f"{name}: the download does not match the expected file; not saved ({url})", file=sys.stderr)
            return 1
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        print(f"Downloaded: {name}")

    palm = ROOT / "test" / "images" / "open_palm.jpg"
    if not palm.exists():
        hands = cv2.imread(str(ROOT / HANDS))
        cv2.imwrite(str(palm), hands[:, : hands.shape[1] // 2])
        print("Made: test/images/open_palm.jpg")
    return 0


if __name__ == "__main__":
    sys.exit(main())
