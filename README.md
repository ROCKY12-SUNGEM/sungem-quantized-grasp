# Gesture-controlled robot arm

Bare-hand gestures move a simulated robot arm. A webcam with [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/gesture_recognizer)
recognizes the gestures, and [PyBullet](https://pybullet.org) simulates a Franka Panda arm. A HuskyLens PRO can be
connected as a second camera.

| Gesture | Arm |
|---|---|
| Open palm | Opens the gripper |
| Fist, fingers facing the webcam | Closes the gripper |
| Pointing up with the index finger | Raises the arm |
| Thumbs down | Lowers the arm |
| No hand, or unsure | Stops the arm |

**Status:** an experiment that works in the simulator. It has never moved a real robot, and has no safety features for one.

## Set up

You need Linux, [uv](https://docs.astral.sh/uv/) and a USB webcam. No webcam is needed for the demo or the tests.
MediaPipe and PyBullet need different Python versions, so there are two environments.

```bash
uv venv --python 3.12 .venv-mp
uv pip install --python .venv-mp/bin/python -r requirements-mp.txt

uv venv --python 3.11 .venv-sim
uv pip install --python .venv-sim/bin/python -r requirements-sim.txt

.venv-mp/bin/python scripts/setup_files.py   # model, test pictures and HuskyLens library
```

## Run

Run everything from the project folder.

```bash
.venv-sim/bin/python scripts/run_arm_sim.py --demo       # the arm picks up a cube by itself
.venv-mp/bin/python scripts/check_webcam.py              # check the webcam and your gestures
.venv-sim/bin/python scripts/run_arm_sim.py --webcam     # control the arm with your hand
```

To pick up the cube: open palm, thumbs down until the arm stops, fist, then pointing up. Click the 3D window and press
`q` to quit. Every program has a `--help`, and VS Code lists them under Run and Debug.

| Program | Purpose |
|---|---|
| `scripts/run_arm_sim.py` | The arm: `--webcam`, `--cascade` (HuskyLens and webcam), `--keyboard`, `--demo`, or HuskyLens alone |
| `scripts/compare_cameras.py` | Measure the accuracy of MediaPipe and the HuskyLens |
| `scripts/check_webcam.py`, `run_mp.py` | Check a webcam; show the hand and gesture |
| `scripts/teach_husky.py`, `run_husky.py` | Teach the HuskyLens; show its results |
| `tools/` | Low-level HuskyLens connection checks |

The HuskyLens port is found automatically. Set `HUSKYLENS_PORT` if the wrong one is chosen.

**Privacy:** `check_webcam.py` and `compare_cameras.py` save camera pictures in `logs/`. They stay on your computer, and
git ignores that folder.

## Test

```bash
.venv-mp/bin/python -m unittest discover -s test
.venv-sim/bin/python -m unittest discover -s test -p test_arm_sim.py
```

## Layout

```text
scripts/            Programs to run
src/hand_skeleton/  Gestures, cameras and the HuskyLens
src/arm_sim/        Arm, gesture sources and the results window
test/               Automatic tests; no devices needed
tools/              HuskyLens connection checks
docs/               Results and design notes
```

More: [results and how it works](docs/project-summary.md) · [the HuskyLens-only attempt](docs/husky-gesture-arm-summary.md) ·
[design notes](docs/design/)

## Contributing, security and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and the [code of conduct](CODE_OF_CONDUCT.md).

The code in this repository is under the [MIT License](LICENSE). Third-party files are downloaded, not included, and
that license does not cover them:
MediaPipe's model and sample pictures come from Google, and `huskylib.py` from
[HuskyLens/HUSKYLENSPython](https://github.com/HuskyLens/HUSKYLENSPython), which states no license.
