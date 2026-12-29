"""HuskyLens + 웹캠 캐스케이드 판정 테스트 (장치 불필요)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_skeleton.cascade import Cascade, HostAnswer
from hand_skeleton.types import HuskyEvent

NAMES = {1: "open_palm", 2: "fist", 3: "pointing_up", 4: "thumbs_down"}


def seen(*ids):
    return HuskyEvent(blocks=[{"id": i, "x": 160, "y": 112, "w": 224, "h": 224} for i in ids])


class CascadeTest(unittest.TestCase):
    def setUp(self):
        self.cascade = Cascade(NAMES)
        self.now = 100.0

    def husky(self, *ids):
        for id_ in ids:
            self.cascade.update(seen(id_), None, self.now)

    def webcam(self, gesture, times=1, score=0.9):
        for _ in range(times):
            self.now += 0.1
            result = self.cascade.update(self.cascade.last_event, HostAnswer(gesture, score, self.now), self.now)
        return result

    def test_husky_alone_never_moves_the_arm(self):
        self.husky(*[1] * 50)
        self.assertEqual(self.cascade.current, "none")

    def test_agreement_is_accepted_sooner_than_webcam_alone(self):
        self.husky(*[2] * 5)
        self.assertEqual([self.webcam("fist"), self.webcam("fist")], ["none", "fist"])
        other = Cascade(NAMES)
        self.cascade = other
        self.husky(1, 2, 1, 2, 1, 2)  # 두 ID 사이에서 흔들림
        self.assertEqual([self.webcam("fist") for _ in range(3)], ["none", "none", "fist"])
        self.assertEqual(self.cascade.decided_by, "webcam")

    def test_steady_but_wrong_husky_is_overruled(self):
        self.husky(*[1] * 20)  # 빈 화면을 open palm으로 계속 보고하는 실제 문제
        self.assertEqual(self.webcam("none", 5), "none")
        self.assertEqual(self.webcam("pointing_up", 3), "pointing_up")
        self.assertGreater(self.cascade.stats["overruled"], 0)

    def test_one_different_answer_stops_the_arm(self):
        self.husky(*[3] * 5)
        self.assertEqual(self.webcam("pointing_up", 2), "pointing_up")
        for answer in ("none", "fist"):
            with self.subTest(answer):
                self.assertEqual(self.webcam(answer), "none")
                self.webcam("pointing_up", 3)

    def test_unsure_or_unused_gestures_count_as_none(self):
        self.husky(*[2] * 5)
        self.assertEqual(self.webcam("fist", 5, score=0.4), "none")
        self.assertEqual(self.webcam("victory", 5), "none")

    def test_same_answer_is_counted_once(self):
        self.husky(*[2] * 5)
        answer = HostAnswer("fist", 0.9, self.now)
        for _ in range(10):
            result = self.cascade.update(self.cascade.last_event, answer, self.now)
        self.assertEqual(result, "none")

    def test_old_or_missing_answer_stops_the_arm(self):
        self.husky(*[3] * 5)
        self.webcam("pointing_up", 2)
        last = HostAnswer("pointing_up", 0.9, self.now)
        self.assertEqual(self.cascade.update(self.cascade.last_event, last, self.now + 2), "none")
        self.webcam("pointing_up", 3)
        self.assertEqual(self.cascade.update(self.cascade.last_event, None, self.now), "none")

    def test_lost_husky_leaves_the_decision_to_the_webcam(self):
        self.cascade.update(HuskyEvent(error="gone"), None, self.now)
        self.assertEqual(self.webcam("fist", 3), "fist")

    def test_checks_continuously_until_settled_then_only_now_and_then(self):
        self.husky(*[2] * 5)
        self.webcam("fist")
        self.assertEqual(self.cascade.check_interval, 0)
        self.webcam("fist")
        self.assertGreater(self.cascade.check_interval, 0)
        self.webcam("none")
        self.assertEqual(self.cascade.check_interval, 0)

    def test_husky_flicker_or_none_escalates_again(self):
        for reading in (1, 0):
            with self.subTest(reading):
                self.cascade = Cascade(NAMES)
                self.husky(*[2] * 5)
                self.webcam("fist", 2)
                self.husky(reading)
                self.assertEqual(self.cascade.check_interval, 0)


if __name__ == "__main__":
    unittest.main()
