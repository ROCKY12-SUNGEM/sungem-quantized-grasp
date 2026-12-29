"""웹캠 프로세스 테스트. 실제 모델과 사진을 쓰며 카메라는 필요 없다."""
import sys
import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_skeleton.vision.frames import VideoClock, camera_name, find_camera, newest_frame
from hand_skeleton.types import Landmark21
from hand_skeleton.vision.host_refiner import HostRefiner
from hand_skeleton.vision.webcam_worker import draw

IMAGES = ROOT / "test" / "images"


def wait_for(condition, seconds=20):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.01)


class HostRefinerTest(unittest.TestCase):
    def start(self, **kwargs):
        refiner = HostRefiner(**kwargs)
        self.addCleanup(refiner.close)
        return refiner

    def test_real_model_answers_with_gesture_and_time(self):
        refiner = self.start(source=IMAGES / "thumbs_down.jpg")
        refiner.request(0)
        wait_for(lambda: refiner.latest()[0])
        answer, error = refiner.latest()
        self.assertEqual((answer.gesture, error), ("thumbs_down", None))
        self.assertLess(abs(time.monotonic() - answer.at), 2)

    def test_missing_camera_is_a_clear_error(self):
        refiner = self.start(camera=99)
        refiner.request(0)
        wait_for(lambda: refiner.latest()[1] != "starting")
        self.assertIn("/dev/video99", refiner.latest()[1])

    def test_stopped_program_is_reported_and_restarted(self):
        refiner = self.start(command=[sys.executable, "-c", "input()"])
        first = refiner.process
        refiner.request(0)
        wait_for(lambda: "stopped" in (refiner.latest()[1] or ""))
        wait_for(lambda: refiner.request(0) or refiner.process is not first, 5)

    def test_waits_for_interval_and_never_queues_requests(self):
        echo = ("import sys,time,json\nn=0\n"
                "for _ in sys.stdin:\n n+=1; time.sleep(.05); print(json.dumps(dict(gesture=str(n),score=1,at=time.monotonic())),flush=True)")
        refiner = self.start(command=[sys.executable, "-c", echo])
        for _ in range(20):
            refiner.request(0)
        wait_for(lambda: refiner.latest()[0])
        for _ in range(20):
            refiner.request(10)
        time.sleep(0.3)
        self.assertEqual(refiner.latest()[0].gesture, "1")


class PictureTest(unittest.TestCase):
    def test_marks_the_hand_without_changing_the_camera_picture(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        hand = Landmark21(points=[(0.5, 0.5, 0.0)] * 21, gesture="fist", gesture_score=0.8)
        picture = draw(frame, [hand], "Arm: fist")
        self.assertEqual(frame.max(), 0)
        self.assertGreater(picture[240, 320].max(), 0)
        self.assertGreater(picture[:60].max(), 0)


class FramesTest(unittest.TestCase):
    def test_old_buffered_pictures_are_skipped(self):
        class Camera:
            grabbed = 0

            def grab(self):
                self.grabbed += 1
                time.sleep(0.03 if self.grabbed > 4 else 0)  # 네 장은 이미 버퍼에 있음
                return True

            def retrieve(self):
                return True, self.grabbed

        self.assertEqual(newest_frame(Camera()), 5)

    def test_finds_the_picture_device_of_a_webcam_with_two_devices(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaisesRegex(FileNotFoundError, "No webcam"):
                find_camera(root)
            for number, index in ((2, 1), (10, 0), (3, 0)):
                node = root / f"video{number}"
                node.mkdir()
                (node / "index").write_text(f"{index}\n")
                (node / "name").write_text("HD Pro Webcam C920\n")
            self.assertEqual(find_camera(root), 3)
            self.assertEqual(camera_name(3, root), "HD Pro Webcam C920")

    def test_unplugged_camera_raises(self):
        with self.assertRaises(RuntimeError):
            newest_frame(type("Gone", (), {"grab": lambda self: False})())

    def test_video_follows_the_clock_and_repeats(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "v.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            for i in range(10):
                writer.write(np.full((64, 64, 3), i * 25, np.uint8))
            writer.release()
            now = [0.0]
            video = VideoClock(path, now=lambda: now[0])
            self.addCleanup(video.release)
            for at, level in ((0, 0), (0.52, 125), (0.91, 225), (1.05, 0)):
                now[0] = at
                self.assertAlmostEqual(int(video.read().mean()), level, delta=3)


if __name__ == "__main__":
    unittest.main()
