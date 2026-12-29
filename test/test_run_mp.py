"""실제 모델과 손 사진으로 run_mp.py를 끝까지 실행하는 테스트 (카메라 불필요)."""
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "test" / "images"


def run_mp(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_mp.py"), "--headless", *map(str, args)],
        capture_output=True, text=True, timeout=120,
    )


def transitions(stdout):
    return re.findall(r"(\w+) -> (\w+)", stdout)


class RunMpTest(unittest.TestCase):
    def test_photos_are_recognized(self):
        for name in ("thumbs_up", "thumbs_down", "victory", "pointing_up", "fist", "open_palm"):
            with self.subTest(name):
                res = run_mp("--input", IMAGES / f"{name}.jpg")
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(transitions(res.stdout), [("none", name)])

    def test_video_prints_changes_and_logs_stable_gesture(self):
        with tempfile.TemporaryDirectory() as tmp:
            video, log = Path(tmp) / "v.avi", Path(tmp) / "v.jsonl"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (420, 420))
            for name in ("thumbs_up", "victory"):
                frame = cv2.resize(cv2.imread(str(IMAGES / f"{name}.jpg")), (420, 420))
                for _ in range(12):
                    writer.write(frame)
            writer.release()

            res = run_mp("--input", video, "--log-jsonl", log)
            self.assertEqual(res.returncode, 0, res.stderr)
            changes = transitions(res.stdout)
            self.assertEqual([new for _, new in changes if new != "none"], ["thumbs_up", "victory"])

            rows = [json.loads(line) for line in log.read_text().splitlines()]
            self.assertEqual(len(rows), 24)
            self.assertEqual(rows[1]["ts_ms"] - rows[0]["ts_ms"], 100)
            self.assertEqual(rows[0]["hands"][0]["stable_gesture"], "none")
            self.assertEqual(rows[-1]["hands"][0]["stable_gesture"], "victory")

    def test_tracks_one_hand_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            photo, log = Path(tmp) / "two.png", Path(tmp) / "two.jsonl"
            hand = cv2.imread(str(IMAGES / "thumbs_up.jpg"))
            cv2.imwrite(str(photo), cv2.hconcat([hand, cv2.flip(hand, 1)]))
            for args, expected in (([], 1), (["--num-hands", 2], 2)):
                with self.subTest(args=args):
                    log.unlink(missing_ok=True)
                    res = run_mp("--input", photo, "--log-jsonl", log, *args)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(len(json.loads(log.read_text())["hands"]), expected)

    def test_missing_input_reports_clear_error(self):
        res = run_mp("--input", "nope.mp4")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Input file not found: nope.mp4", res.stderr)


if __name__ == "__main__":
    unittest.main()
