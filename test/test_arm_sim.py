"""실행: .venv-sim/bin/python -m unittest discover -s test -p test_arm_sim.py"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    import pybullet  # noqa: F401
except ImportError as exc:
    raise unittest.SkipTest("needs .venv-sim") from exc

from arm_sim.arm import FLOOR_Z, CEILING_Z, MAX_SPEED, ArmSim


class ArmSimTest(unittest.TestCase):
    def setUp(self):
        self.arm = ArmSim(gui=False)
        self.addCleanup(self.arm.close)

    def hold(self, gesture, seconds):
        self.arm.command(gesture)
        self.arm.advance(seconds)

    def test_pointing_up_raises_and_thumbs_down_lowers(self):
        start = self.arm.hand_position()[2]
        self.hold("pointing_up", 1)
        up = self.arm.hand_position()[2]
        self.assertGreater(up, start + 0.08)
        self.hold("thumbs_down", 2)
        self.assertLess(self.arm.hand_position()[2], up - 0.15)

    def test_no_hand_and_unknown_gesture_stop_the_arm(self):
        for gesture in ("none", "victory"):
            with self.subTest(gesture):
                self.hold("pointing_up", 0.5)
                self.hold(gesture, 0.5)  # 감속 시간
                before = self.arm.hand_position()
                self.hold(gesture, 1)
                for a, b in zip(before, self.arm.hand_position()):
                    self.assertAlmostEqual(a, b, delta=0.003)

    def test_open_palm_opens_and_fist_closes_gripper(self):
        self.hold("fist", 1)
        self.assertLess(self.arm.gripper_width(), 0.005)
        self.hold("open_palm", 1)
        self.assertGreater(self.arm.gripper_width(), 0.075)

    def test_height_stays_inside_limits(self):
        self.hold("thumbs_down", 6)
        self.assertGreater(self.arm.hand_position()[2], FLOOR_Z - 0.01)
        self.hold("pointing_up", 8)
        self.assertLess(self.arm.hand_position()[2], CEILING_Z + 0.01)

    def test_speed_is_limited(self):
        self.arm.command("pointing_up")
        self.arm.advance(0.5)
        z = self.arm.hand_position()[2]
        self.arm.advance(0.5)
        self.assertLess((self.arm.hand_position()[2] - z) / 0.5, MAX_SPEED * 1.2)

    def test_slower_speed_can_be_chosen(self):
        self.arm.speed = 0.05
        start = self.arm.hand_position()[2]
        self.hold("pointing_up", 1)
        self.assertAlmostEqual(self.arm.hand_position()[2] - start, 0.05, delta=0.015)

    def test_keyboard_jog_moves_sideways(self):
        y = self.arm.hand_position()[1]
        self.arm.jog(0, 1, 0)
        self.arm.advance(1)
        self.assertGreater(self.arm.hand_position()[1], y + 0.08)

    def test_gestures_alone_pick_up_cube_and_keep_it_when_hand_leaves(self):
        for gesture, seconds in (("open_palm", 1), ("thumbs_down", 3), ("fist", 1), ("pointing_up", 1.5), ("none", 2)):
            self.hold(gesture, seconds)
        self.assertGreater(self.arm.cube_position()[2], 0.12)


class RunArmSimTest(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/run_arm_sim.py"), *args],
                              capture_output=True, text=True, timeout=50)

    def test_demo_lifts_cube(self):
        res = self.run_script("--demo", "--headless")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Cube lifted", res.stdout)

    def test_cascade_works_on_the_webcam_alone_when_husky_is_lost(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.jsonl"
            res = self.run_script("--cascade", "--headless", "--duration", "15", "--port", "/dev/null",
                                  "--webcam-input", str(ROOT / "test/images/thumbs_down.jpg"), "--log-jsonl", str(log))
            rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertRegex(res.stdout, r"(?m)^\S+ thumbs_down$")
        self.assertEqual((rows[-1]["husky"], rows[-1]["arm"], rows[-1]["decided_by"]), (None, "thumbs_down", "webcam"))

    def test_webcam_only_moves_the_arm_without_any_husky(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "run.jsonl"
            res = self.run_script("--webcam", "--headless", "--duration", "15", "--port", "/dev/nope",
                                  "--webcam-input", str(ROOT / "test/images/thumbs_down.jpg"), "--log-jsonl", str(log))
            rows = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertRegex(res.stdout, r"(?m)^\S+ thumbs_down$")
        self.assertNotIn("HuskyLens", res.stdout)
        self.assertEqual([row["arm"] for row in rows[:3]], ["none", "none", "thumbs_down"])

    def test_missing_husky_port_is_a_clear_error(self):
        res = self.run_script("--headless", "--duration", "1", "--port", "/dev/nope")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("/dev/nope not found", res.stderr)

    def test_missing_hand_limits_is_a_clear_error(self):
        res = self.run_script("--headless", "--duration", "1", "--port", "/dev/null", "--hand-shape", "/nope.json")
        self.assertEqual(res.returncode, 1)
        self.assertIn("teach_husky.py --hand", res.stderr)


if __name__ == "__main__":
    unittest.main()
