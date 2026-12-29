"""손 확인(색+크기) 후 분류 테스트 (장치 불필요)."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_skeleton.husky.hand_gate import GatedHuskyPoller, HandShape
from hand_skeleton.husky.gestures import HuskyGestures
from hand_skeleton.husky.teach import TeachError, teach_hand
from hand_skeleton.types import HuskyEvent

COLOR, CLASSIFY = "ALGORITHM_COLOR_RECOGNITION", "ALGORITHM_OBJECT_CLASSIFICATION"
SHAPE = HandShape(w=(60, 160), h=(70, 200), aspect=(0.4, 1.3))
HAND = (150, 110, 100, 130)
BACKGROUND = (22, 123, 45, 85)  # 실제 장치에서 왼쪽 끝에 계속 보이던 박스


def block(x, y, w, h, id_=1):
    return SimpleNamespace(type="BLOCK", ID=id_, x=x, y=y, width=w, height=h)


class FakeLens:
    """색 모드는 scene 박스를, 분류 모드는 빈 화면에서도 항상 제스처 1을 보낸다."""

    def __init__(self, *_args, speed=9600):
        self.checkOnceAgain = True
        self.huskylensSer = SimpleNamespace(close=lambda: None)
        self.scene = []
        self.modes = []
        self.learned = 0
        self.log = []
        FakeLens.last = self

    def knock(self):
        return "OK"

    def algorthim(self, name):
        self.modes.append(name)
        self.mode = name
        return "OK"

    def requestAll(self):
        return [block(*b) for b in self.scene] if self.mode == COLOR else [block(160, 112, 224, 224)]

    def learnedObjCount(self):
        return self.learned

    def forget(self):
        self.log.append("forget")
        self.learned = 0
        return "OK"

    def learn(self, id_):
        self.log.append(("learn", id_))
        self.learned = 1
        return "OK"


def wait_for(condition, seconds=3):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.002)


class HandShapeTest(unittest.TestCase):
    def test_accepts_hand_and_rejects_other_sizes_and_proportions(self):
        self.assertTrue(SHAPE.fits(*HAND[2:]))
        for size in (BACKGROUND[2:], (300, 220), (158, 75)):
            with self.subTest(size):
                self.assertFalse(SHAPE.fits(*size))

    def test_limits_from_measured_boxes_ignore_rare_outliers(self):
        shape = HandShape.from_sizes([(100, 130)] * 98 + [(5, 5), (320, 240)])
        self.assertTrue(shape.fits(110, 125))
        self.assertFalse(shape.fits(5, 5))
        self.assertFalse(shape.fits(320, 240))

    def test_saved_limits_load_back(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "shape.json"
            SHAPE.save(path)
            self.assertEqual(HandShape.load(path), SHAPE)


class GestureClearTest(unittest.TestCase):
    def test_missing_hand_clears_gesture_immediately(self):
        gestures = HuskyGestures({1: "open_palm"}, hold_polls=1)
        gestures.update(HuskyEvent(blocks=[{"id": 1, "x": 160, "y": 112, "w": 224, "h": 224}], hand=True))
        self.assertEqual(gestures.update(HuskyEvent(hand=False)), ("open_palm", "none"))


class GatedPollerTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch("hand_skeleton.husky.poller.HuskyLensLibrary", FakeLens)
        patcher.start()
        self.addCleanup(patcher.stop)
        FakeLens.last = None
        self.poller = GatedHuskyPoller("fake", SHAPE, interval_s=0.002, classify_s=0.05, settle_s=0.02)
        self.addCleanup(self.poller.close)
        wait_for(lambda: self.poller.latest().hand is False)
        self.lens = FakeLens.last

    def test_empty_or_background_scene_never_starts_classification(self):
        for scene in ([], [BACKGROUND], [(*HAND, 2)]):  # 마지막: 다른 색 ID
            with self.subTest(scene):
                self.lens.scene = scene
                time.sleep(0.1)
                self.assertNotIn(CLASSIFY, self.lens.modes)
                self.assertEqual(self.poller.latest(), HuskyEvent(hand=False))

    def test_one_flicker_does_not_start_classification(self):
        replies = iter([[block(*HAND)], [], [block(*HAND)], [block(*HAND)], []])
        self.lens.requestAll = lambda: next(replies, [])
        time.sleep(0.1)
        self.assertNotIn(CLASSIFY, self.lens.modes)

    def test_hand_starts_classification_and_leaving_stops_it(self):
        self.lens.scene = [BACKGROUND, HAND]
        wait_for(lambda: self.poller.latest().hand)
        self.assertEqual(self.poller.latest().blocks[0]["id"], 1)
        self.lens.scene = [BACKGROUND]
        wait_for(lambda: self.poller.latest().hand is False)
        time.sleep(0.1)
        self.assertEqual(self.lens.modes[-1], COLOR)
        self.assertIs(self.poller.latest().hand, False)

    def test_gesture_is_kept_during_rechecks_while_hand_stays(self):
        self.lens.scene = [HAND]
        wait_for(lambda: self.poller.latest().hand)
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            self.assertTrue(self.poller.latest().hand)
            time.sleep(0.002)
        self.assertGreater(self.lens.modes.count(COLOR), 2)

    def test_dial_turned_back_to_classification_while_waiting_is_corrected(self):
        self.lens.mode = CLASSIFY
        wait_for(lambda: self.lens.mode == COLOR)
        self.assertIs(self.poller.latest().hand, False)

    def test_lost_connection_is_reported(self):
        self.lens.checkOnceAgain = False
        wait_for(lambda: self.poller.latest().error)


class TeachHandTest(unittest.TestCase):
    def run_teach(self, lens, empty=(), erase="erase", again="n", hand=HAND):
        said = []

        def ask(prompt):
            said.append(prompt)
            if "erase" in prompt:
                return erase
            if "again" in prompt:
                return again
            if "covers" in prompt:  # 색 학습용 손바닥
                lens.scene = [HAND]
            else:
                lens.scene = list(empty) if "away" in prompt else [hand] if hand else []
            return ""

        shape = teach_hand(lens, ["open_palm", "fist"], ask=ask, say=said.append, sleep=lambda _s: None, readings=10)
        return shape, "\n".join(said)

    def test_learns_color_and_measures_limits(self):
        lens = FakeLens()
        shape, _ = self.run_teach(lens, empty=[BACKGROUND])
        self.assertEqual((set(lens.modes), lens.log), ({COLOR}, [("learn", 1)]))
        self.assertTrue(shape.fits(*HAND[2:]))
        self.assertFalse(shape.fits(*BACKGROUND[2:]))

    def test_existing_color_is_kept_unless_confirmed(self):
        lens = FakeLens()
        lens.learned = 1
        with self.assertRaises(TeachError):
            self.run_teach(lens, erase="yes")
        self.assertEqual(lens.log, [])
        self.run_teach(lens)
        self.assertEqual(lens.log, ["forget", ("learn", 1)])

    def test_refuses_when_empty_scene_looks_like_a_hand(self):
        with self.assertRaisesRegex(TeachError, "background"):
            self.run_teach(FakeLens(), empty=[HAND])

    def test_mode_change_while_measuring_is_corrected_not_counted(self):
        lens = FakeLens()
        real, calls = lens.requestAll, [0]

        def request():
            calls[0] += 1
            if calls[0] % 7 == 3:  # 측정 중 장치가 분류 모드로 바뀜
                lens.mode = CLASSIFY
            return real()

        lens.requestAll = request
        _, said = self.run_teach(lens)
        self.assertIn("open_palm: hand found 100%", said)
        self.assertIn("changed mode", said)
        self.assertGreater(lens.modes.count(COLOR), 1)

    def test_mode_change_while_waiting_for_enter_does_not_learn_in_wrong_mode(self):
        lens = FakeLens()
        real_learn, learned_in = lens.learn, []
        lens.learn = lambda id_: (learned_in.append(lens.mode), real_learn(id_))[1]

        def ask(prompt):
            lens.scene = [] if "away" in prompt else [HAND]
            lens.mode = CLASSIFY  # 사용자를 기다리는 동안 장치가 모드를 바꿈
            return "q"

        teach_hand(lens, ["fist"], ask=ask, say=lambda _t: None, sleep=lambda _s: None, readings=10)
        self.assertEqual(learned_in, [COLOR])

    def test_unseen_palm_is_reported_before_measuring_gestures(self):
        prompts = []

        def ask(prompt):
            prompts.append(prompt)
            return "q"

        with self.assertRaisesRegex(TeachError, "palm"):
            teach_hand(FakeLens(), ["fist"], ask=ask, say=lambda _t: None, sleep=lambda _s: None, readings=10)
        self.assertFalse([p for p in prompts if "fist" in p])

    def test_enter_alone_tries_again(self):
        lens = FakeLens()
        answers = iter(["", "", "q"])  # 손바닥, 다시, (두 번째) 손바닥
        with self.assertRaises(TeachError):
            teach_hand(lens, ["fist"], ask=lambda _p: next(answers, "q"), say=lambda _t: None,
                       sleep=lambda _s: None, readings=10)
        self.assertEqual(lens.log.count(("learn", 1)), 2)

    def test_stops_when_color_mode_cannot_be_kept(self):
        lens = FakeLens()
        lens.requestAll = lambda: [block(160, 112, 224, 224)]
        with self.assertRaisesRegex(TeachError, "Color Recognition"):
            self.run_teach(lens)

    def test_missed_hand_is_named_even_when_background_also_passes(self):
        lens = FakeLens()
        real, calls = lens.requestAll, [0]

        def request():
            calls[0] += 1
            return real() if calls[0] % 2 or calls[0] > 30 else []

        lens.requestAll = request
        with self.assertRaisesRegex(TeachError, "missed.*background"):
            self.run_teach(lens, empty=[HAND])

    def test_refuses_when_palm_is_seen_but_gestures_are_not(self):
        with self.assertRaisesRegex(TeachError, "never seen on your hand"):
            self.run_teach(FakeLens(), hand=None)


if __name__ == "__main__":
    unittest.main()
