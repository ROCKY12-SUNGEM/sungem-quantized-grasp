"""분류 결과 모니터 테스트 (장치와 화면 불필요)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arm_sim.monitor import MonitorFeed, Readings
from hand_skeleton.cascade import HostAnswer
from hand_skeleton.types import HuskyEvent

NAMES = {1: "open_palm", 2: "fist"}


def seen(id_, hand=True):
    return HuskyEvent(blocks=[{"id": id_, "x": 160, "y": 112, "w": 224, "h": 224}], hand=hand)


class ReadingsTest(unittest.TestCase):
    def setUp(self):
        self.readings = Readings(NAMES, window=4)

    def test_shares_come_from_recent_new_readings_only(self):
        repeated = seen(1)
        for event in (seen(2), repeated, repeated, repeated, seen(1), seen(1), seen(7)):
            state = self.readings.update(event, "fist")
        self.assertEqual(state["shares"], {"open_palm": 0.75, "fist": 0.0, "other": 0.25})
        self.assertEqual((state["seen"], state["arm"]), ("ID 7: not a taught gesture", "fist"))

    def test_status_tells_waiting_classifying_and_disconnected_apart(self):
        cases = ((HuskyEvent(hand=False), "No hand: not classifying"), (seen(1), "Hand found: classifying"),
                 (seen(1, hand=None), "Classifying (no hand check)"), (HuskyEvent(error="gone"), "HuskyLens: gone"))
        for event, status in cases:
            with self.subTest(status):
                self.assertEqual(self.readings.update(event, "none")["status"], status)

    def test_no_hand_and_errors_are_not_counted_as_readings(self):
        self.readings.update(seen(1), "none")
        for event in (HuskyEvent(hand=False), HuskyEvent(error="gone")):
            state = self.readings.update(event, "none")
        self.assertEqual((state["shares"]["open_palm"], state["seen"]), (1.0, "-"))

    def test_box_from_another_mode_is_not_a_classification(self):
        event = HuskyEvent(blocks=[{"id": 1, "x": 45, "y": 50, "w": 28, "h": 28}])
        state = self.readings.update(event, "none")
        self.assertEqual((state["status"], state["seen"]), ("HuskyLens is in another mode", "-"))


class WebcamReadingsTest(unittest.TestCase):
    def test_counts_each_picture_once_and_shows_unused_gestures(self):
        readings = Readings(NAMES, window=4)
        first = HostAnswer("fist", 0.8, 1.0)
        for answer in (first, first, HostAnswer("thumbs_up", 0.7, 2.0)):
            state = readings.update_webcam(answer, None, "none")
        self.assertEqual(state["shares"], {"open_palm": 0.0, "fist": 0.5, "other": 0.5})
        self.assertEqual((state["status"], state["seen"]), ("Webcam: connected", "thumbs_up (0.70)"))

    def test_lost_webcam_is_shown_and_not_counted(self):
        state = Readings(NAMES).update_webcam(None, "unplugged", "none")
        self.assertEqual((state["status"], state["seen"], state["shares"]["other"]), ("Webcam: unplugged", "-", 0.0))


class MonitorFeedTest(unittest.TestCase):
    def test_closed_or_stuck_window_never_stops_the_simulator(self):
        for code in ("pass", "import time; time.sleep(30)"):
            with self.subTest(code):
                feed = MonitorFeed([sys.executable, "-c", code])
                for i in range(3000):
                    feed.send({"n": i, "pad": "x" * 200})
                feed.close()
                self.assertIsNotNone(feed.process.poll())


if __name__ == "__main__":
    unittest.main()
