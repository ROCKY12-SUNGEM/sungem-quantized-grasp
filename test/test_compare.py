"""두 카메라 비교 테스트 (장치 불필요)."""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from compare_cameras import EXAMPLES, PROMPTS, PictureFolder, load_examples, plan, record
from hand_skeleton.compare import accuracy, framing_problem, report
from hand_skeleton.types import HuskyEvent, Landmark21


def row(truth, webcam, husky):
    return {"truth": truth, "webcam": webcam, "husky": husky}


class ReportTest(unittest.TestCase):
    def test_each_gesture_counts_equally(self):
        rows = [row("none", "none", "fist")] * 9 + [row("fist", "none", "fist")]
        self.assertEqual((accuracy(rows, "webcam"), accuracy(rows, "husky")), (0.5, 0.5))

    def test_failed_husky_readings_are_left_out_and_reported(self):
        rows = [row("fist", "fist", None), row("fist", "open_palm", "fist")]
        self.assertEqual(accuracy(rows, "husky"), 1.0)
        text = report(rows)
        self.assertIn("| fist | 2 | 50% | 100% | open_palm 1 | - |", text)
        self.assertIn("HuskyLens gave no usable reading in 1 of 2 samples", text)

    def test_no_husky_data_is_not_zero_percent(self):
        self.assertIn("| fist | 1 | 100% | no data |", report([row("fist", "fist", None)]))


class FramingTest(unittest.TestCase):
    def test_tells_missing_cut_off_and_too_close_hands_apart(self):
        def hand(low, high):
            return [Landmark21([(0.5, low, 0.0), (0.6, high, 0.0)])]
        cases = (("fist", hand(0.3, 0.7), None), ("fist", [], "no hand"), ("fist", hand(0.5, 1.02), "cut off"),
                 ("fist", hand(0.05, 0.95), "too close"), ("none", [], None), ("none", hand(0.3, 0.7), "hand in view"))
        for truth, hands, problem in cases:
            with self.subTest(truth=truth, problem=problem):
                self.assertEqual(framing_problem(truth, hands), problem)

    def test_report_warns_about_badly_framed_samples(self):
        text = report([row("fist", "none", "fist") | {"framing": "cut off"}, row("fist", "fist", "fist") | {"framing": None}])
        self.assertIn("1 of 2 samples", text)
        self.assertIn("fist: cut off 1", text)


class RecordTest(unittest.TestCase):
    def test_nothing_is_recorded_until_space_is_pressed(self):
        shown = []

        def display(frame, title, detail, **options):
            shown.append((options["recording"], options["warning"]))
            return ord(" ") if len(shown) == 5 else 255

        frame = np.zeros((48, 64, 3), np.uint8)
        next(record(["fist"], lambda: frame, lambda *_: [], HuskyEvent, None, 1, display, settle_s=0))
        self.assertEqual(shown, [(False, "no hand")] * 5 + [(True, "no hand")])

    def test_every_gesture_has_an_example_picture(self):
        self.assertEqual(set(load_examples()), set(PROMPTS) - {"none"})
        self.assertEqual(set(EXAMPLES), set(PROMPTS) - {"none"})

    def run_step(self, truth, hands, event):
        frame = np.zeros((48, 64, 3), np.uint8)
        return next(record([truth], lambda: frame, lambda *_: hands, lambda: event, 0, 1, lambda *_, **__: None))

    def test_both_cameras_are_scored_against_the_shown_gesture(self):
        event = HuskyEvent(blocks=[{"id": 2, "x": 160, "y": 112, "w": 224, "h": 224}])
        got = self.run_step("open_palm", [Landmark21([], gesture="open_palm", gesture_score=0.7)], event)
        self.assertEqual((got["webcam_correct"], got["husky"], got["husky_correct"]), (True, "fist", False))

    def test_unsure_and_unused_gestures_count_as_none_but_stay_in_the_log(self):
        for gesture, score in (("fist", 0.4), ("victory", 0.9)):
            got = self.run_step("fist", [Landmark21([], gesture=gesture, gesture_score=score)], HuskyEvent(error="gone"))
            self.assertEqual((got["webcam"], got["webcam_raw"], got["husky_correct"]), ("none", gesture, None))

    def test_only_webcam_mistakes_are_saved_as_clean_pictures(self):
        fist = Landmark21([(0.5, 0.25, 0.0)] * 21, gesture="fist", gesture_score=0.9)
        frame = np.full((48, 64, 3), 90, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            keep = PictureFolder(Path(folder) / "run")
            for truth, hands, name in (("fist", [fist], None), ("none", [fist], "001_none_seen_fist.jpg"),
                                       ("fist", [], "002_fist_seen_none.jpg")):
                got = next(record([truth], lambda: frame, lambda *_: hands, HuskyEvent, 0, 1, lambda *_, **__: None, keep))
                self.assertEqual((got["picture"], got["hand_found"]), (name, bool(hands)))
                self.assertEqual(len(got["points"]), 21 if hands else 0)
            self.assertEqual(cv2.imread(str(Path(folder) / "run/001_none_seen_fist.jpg")).shape, (48, 64, 3))
            self.assertEqual(keep.count, 2)

    def test_every_round_has_every_gesture_and_no_repeats_in_a_row(self):
        for _ in range(50):
            steps = plan(3)
            self.assertEqual({name: steps.count(name) for name in PROMPTS}, dict.fromkeys(PROMPTS, 3))
            self.assertTrue(all(a != b for a, b in zip(steps, steps[1:])))


if __name__ == "__main__":
    unittest.main()
