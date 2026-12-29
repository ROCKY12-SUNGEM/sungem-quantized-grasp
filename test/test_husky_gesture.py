"""HuskyLens 학습 ID -> 제스처 변환 테스트 (장치 불필요)."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_skeleton.husky.gestures import DEFAULT_GESTURE_IDS, HuskyGestures, is_other_mode, parse_gesture_ids
from hand_skeleton.husky.port import find_port
from hand_skeleton.husky.poller import HuskyLensPoller
from hand_skeleton.types import HuskyEvent


def seen(*ids):
    return HuskyEvent(blocks=[{"id": i, "x": 160, "y": 112, "w": 224, "h": 224} for i in ids])


def small_box(id_):  # 실제 로그에서 다른 모드로 바뀌었을 때 온 박스
    return HuskyEvent(blocks=[{"id": id_, "x": 45, "y": 50, "w": 28, "h": 28}])


class FakeLens:
    """모드 명령에 따라 응답 박스가 달라지는 HuskyLens 시뮬레이터."""

    def __init__(self, *_args, speed=9600):
        self.checkOnceAgain = True
        self.huskylensSer = SimpleNamespace(close=lambda: None)
        self.commands = []
        FakeLens.last = self

    def knock(self):
        return True

    def algorthim(self, name):
        self.commands.append(name)
        self.mode = name
        return True

    def requestAll(self):
        size = 224 if self.mode == "ALGORITHM_OBJECT_CLASSIFICATION" else 28
        return [SimpleNamespace(type="BLOCK", ID=1, x=160, y=112, width=size, height=size)]


def wait_for(condition):
    deadline = time.monotonic() + 3
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.005)


class ModeProtectionTest(unittest.TestCase):
    def test_only_boxes_from_another_mode_are_flagged(self):
        self.assertTrue(is_other_mode(small_box(1)))
        for event in (seen(1), seen(0), HuskyEvent(), HuskyEvent(error="gone")):
            self.assertFalse(is_other_mode(event))

    def test_known_id_from_another_mode_is_never_a_gesture(self):
        gestures = HuskyGestures({1: "open_palm"}, hold_polls=1)
        self.assertEqual([gestures.update(small_box(1)) for _ in range(5)], [None] * 5)

    def test_mode_change_clears_gesture_immediately(self):
        gestures = HuskyGestures({1: "open_palm"}, hold_polls=3)
        for _ in range(3):
            gestures.update(seen(1))
        self.assertEqual(gestures.update(small_box(1)), ("open_palm", "none"))

    def test_poller_switches_device_back_on_request(self):
        with mock.patch("hand_skeleton.husky.poller.HuskyLensLibrary", FakeLens):
            poller = HuskyLensPoller("fake", "ALGORITHM_OBJECT_CLASSIFICATION", interval_s=0.005)
            try:
                wait_for(lambda: poller.latest().blocks)
                FakeLens.last.mode = "ALGORITHM_OBJECT_RECOGNITION"  # 누군가 다이얼을 돌림
                wait_for(lambda: is_other_mode(poller.latest()))
                poller.reselect_algorithm()
                wait_for(lambda: poller.latest().blocks and not is_other_mode(poller.latest()))
                self.assertEqual(FakeLens.last.commands, ["ALGORITHM_OBJECT_CLASSIFICATION"] * 2)
            finally:
                poller.close()


class ParseGestureIdsTest(unittest.TestCase):
    def test_default_ids(self):
        self.assertEqual(parse_gesture_ids(DEFAULT_GESTURE_IDS), {1: "open_palm", 2: "fist", 3: "pointing_up", 4: "thumbs_down"})

    def test_bad_values_are_rejected(self):
        for text in ("", "fist", "x=fist", "0=fist", "1=", "1=fist,1=pinch"):
            with self.subTest(text), self.assertRaises(ValueError):
                parse_gesture_ids(text)


class HuskyGesturesTest(unittest.TestCase):
    def setUp(self):
        self.gestures = HuskyGestures({1: "open_palm", 2: "fist"}, hold_polls=3)

    def feed(self, *events):
        return [self.gestures.update(e) for e in events]

    def test_change_reported_after_hold(self):
        self.assertEqual(self.feed(seen(2), seen(2), seen(2), seen(2)), [None, None, ("none", "fist"), None])

    def test_same_snapshot_read_again_does_not_count(self):
        event = seen(2)
        self.assertEqual(self.feed(event, event, event, event), [None] * 4)

    def test_unlearned_and_unmapped_ids_are_not_gestures(self):
        self.assertEqual(self.feed(*[seen(0, 7) for _ in range(5)]), [None] * 5)

    def test_lost_connection_clears_gesture_immediately(self):
        self.feed(seen(2), seen(2), seen(2))
        self.assertEqual(self.gestures.update(HuskyEvent(error="gone")), ("fist", "none"))
        self.assertEqual(self.gestures.current, "none")


class PortTest(unittest.TestCase):
    def test_prefers_the_ftdi_adapter_and_reports_when_nothing_is_connected(self):
        with tempfile.TemporaryDirectory() as folder:
            dev = Path(folder)
            self.assertIsNone(find_port(dev))
            (dev / "ttyUSB0").touch()
            self.assertEqual(find_port(dev), str(dev / "ttyUSB0"))
            (dev / "serial/by-id").mkdir(parents=True)
            (dev / "serial/by-id/usb-FTDI_adapter").touch()
            self.assertEqual(find_port(dev), str(dev / "serial/by-id/usb-FTDI_adapter"))


if __name__ == "__main__":
    unittest.main()
