"""실행: .venv-mp/bin/python -m unittest discover -s test -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hand_skeleton.gesture import GestureStabilizer, hand_keys, resolve_gesture

OPEN = [(0.5, 0.9, 0.0)] * 21
OPEN[9] = (0.5, 0.5, 0.0)
OPEN[4], OPEN[8] = (0.2, 0.5, 0.0), (0.5, 0.2, 0.0)
PINCH = list(OPEN)
PINCH[4], PINCH[8] = (0.40, 0.4, 0.0), (0.42, 0.4, 0.0)


class ResolveGestureTest(unittest.TestCase):
    def test_model_label_is_mapped_to_project_name(self):
        self.assertEqual(resolve_gesture("Thumb_Up", 0.9, OPEN), ("thumbs_up", 0.9))

    def test_pinch_rule_fills_in_when_model_has_no_gesture(self):
        self.assertEqual(resolve_gesture("None", 0.8, PINCH)[0], "pinch")

    def test_recognized_model_gesture_wins_over_pinch_rule(self):
        self.assertEqual(resolve_gesture("Closed_Fist", 0.8, PINCH)[0], "fist")

    def test_no_gesture_and_no_pinch_is_none(self):
        self.assertEqual(resolve_gesture("None", 0.8, OPEN), ("none", 0.0))


class HandKeysTest(unittest.TestCase):
    def test_duplicate_handedness_gets_distinct_keys(self):
        self.assertEqual(hand_keys(["Right", "Left", "Right"]), ["Right", "Left", "Right#2"])


class GestureStabilizerTest(unittest.TestCase):
    def feed(self, stab, *gestures):
        return [stab.update({} if g is None else {"Right": (g, 0.9)}) for g in gestures]

    def test_change_reported_once_after_hold(self):
        out = self.feed(GestureStabilizer(3), "fist", "fist", "fist", "fist")
        self.assertEqual(out, [[], [], [("Right", "none", "fist", 0.9)], []])

    def test_single_frame_flicker_is_ignored(self):
        stab = GestureStabilizer(3)
        self.feed(stab, "fist", "fist", "fist")
        self.assertEqual(self.feed(stab, "victory", "fist", "victory", "victory"), [[]] * 4)
        self.assertEqual(stab.current("Right"), "fist")

    def test_hand_leaving_returns_to_none_after_hold(self):
        stab = GestureStabilizer(2)
        self.feed(stab, "fist", "fist")
        self.assertEqual(self.feed(stab, None, None), [[], [("Right", "fist", "none", 0.0)]])


if __name__ == "__main__":
    unittest.main()
