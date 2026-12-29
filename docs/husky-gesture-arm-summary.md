# HuskyLens gesture control: summary

Status on 2026-12-27. This is the record of the HuskyLens-only attempt. The webcam replaced it on 2026-12-29: see
[project-summary.md](project-summary.md).

**Goal:** control a robot arm with hand gestures seen by the HuskyLens PRO, in a PyBullet simulator first.

**Where it stands:** gestures have moved the simulated arm live, but unreliably, and the HuskyLens also reports
gestures when no hand is there. A hand check to prevent that is written and tested with a fake HuskyLens. It has not
worked on the real device yet, because teaching the skin color failed.

## Gestures

| ID | Gesture | Arm |
|---|---|---|
| 1 | Open palm | Opens the gripper |
| 2 | Fist | Closes the gripper |
| 3 | Pointing up | Raises the arm |
| 4 | Thumbs down | Lowers the arm |
| - | No hand | Stops the arm; the gripper stays as it is |

"No hand" is no longer taught as a gesture. The hand check replaces it.

## How the hand check works

Object Classification always picks the closest gesture, even for an empty scene. So the program now:

1. Waits in Color Recognition with the arm stopped.
2. Looks for a box of the learned skin color with a hand-like size and proportions, 3 readings in a row.
3. Switches to Object Classification for about 0.6 s to read the gesture.
4. Checks for the hand again, and stops the arm if it is gone.

The arm moves at 0.08 m/s instead of 0.15 m/s, because it reacts later. With the fake HuskyLens it stopped about
1.3 s after the hand left.

**Limits:**

- "Shape" is only the width, height and proportions of the color box, not a real outline.
- Faces, bare arms and wood can pass as a hand.
- It does not stop one gesture being mistaken for another.

## Results on the real HuskyLens

**Switching modes** (9 times each way, no lost replies): first result after 0.10-0.19 s in Color Recognition and
0.50-0.59 s in Object Classification.

**First attempt at teaching the skin color:** failed, so no hand limits were saved.

| Shown | Counted as a hand | Needed |
|---|---|---|
| Open palm | 30% | 80% or more |
| Fist | 43% | 80% or more |
| Pointing up | 3% | 80% or more |
| Thumbs down | 33% | 80% or more |
| Empty scene | 10% | 5% or less |

**Simulator with live gestures, before the hand check** (50 s): 30 gesture changes, 12 of them shorter than 1 s.

**Second attempt at teaching the skin color:** failed. The HuskyLens had changed mode, so the palm was learned in Object
Classification instead (see below).

**Long simulator run without the hand check** (18:57 to 22:40 on 2026-12-26, no connection loss): open palm was reported
about 98% of the time, including over an hour without a change. Empty space seems to be read as open palm. About half of
the 180 changes lasted less than 1 s.

## Open problems

- **Patchy color match.** The color boxes were mostly small and jumped around.
- **Unexpected mode changes.** The HuskyLens sometimes goes from Color Recognition to Object Classification without a
  command from the program. The cause is unknown; someone may have touched the dial or button. In the second attempt at
  teaching the skin color, this sent the palm to Object Classification, so no color was learned. Teaching now sets the
  mode before learning and measuring, and checks it again before every sample and reading, but this has not been tried on the real device yet.
- **Odd learned count.** Object Classification reported 239 learned IDs instead of 5, then 240 after that stray palm.
  It is not known what this number counts, or whether the gestures are damaged. Teaching them again is the safe choice.
- **No backup.** The gestures have not been saved to the SD card.

## Next steps

1. Use bright, even light and a plain background that is not skin-colored. Keep your face and arm out of view, and do
   not touch the HuskyLens dial.
2. Teach the skin color, then the gestures. Each asks you to type `erase` before deleting what was learned.
3. Save to an SD card slot from 0 to 4 when asked. This overwrites that slot.
4. Run the simulator, first with no hand in view, then with each gesture.
5. If the hand is still missed in good light, try a solid green or blue glove. It uses the same code.

## Commands

Run these from the project folder. Only one program can use the HuskyLens at a time.

```bash
# Teach
.venv-mp/bin/python scripts/teach_husky.py --hand   # skin color and hand size
.venv-mp/bin/python scripts/teach_husky.py          # the four gestures

# Simulator
.venv-sim/bin/python scripts/run_arm_sim.py                  # HuskyLens with the hand check
.venv-sim/bin/python scripts/run_arm_sim.py --no-hand-check  # HuskyLens without it
.venv-sim/bin/python scripts/run_arm_sim.py --keyboard       # keyboard only
.venv-sim/bin/python scripts/run_arm_sim.py --demo           # picks up the cube by itself

# Show gestures only (no hand check)
.venv-mp/bin/python scripts/run_husky.py --gestures

# Tests
.venv-mp/bin/python -m unittest discover -s test
.venv-sim/bin/python -m unittest discover -s test -p test_arm_sim.py
```

The simulator needs `config/hand_shape.json`, which `teach_husky.py --hand` creates when it succeeds. Until then, use
`--no-hand-check`, `--keyboard` or `--demo`.

With the HuskyLens, the simulator also opens a window that shows the classification results: the latest ID, the share of
each gesture in the last 30 readings, and what is sent to the arm. Use `--no-monitor` to leave it out. The HuskyLens
sends no video or confidence score, so the window cannot show them.

Quit the simulator with `q` in the 3D window. Closing it with X can end the program with a display error.

A gesture must be read 5 times in a row (about 0.4 s) before the simulator uses it.

## Main files

| File | Purpose |
|---|---|
| `src/hand_skeleton/husky/hand_gate.py` | Hand check: waits for a hand, then classifies |
| `src/hand_skeleton/husky/gestures.py` | Turns learned IDs into steady gestures |
| `src/hand_skeleton/husky/teach.py` | Teaching steps for the skin color and the gestures |
| `src/hand_skeleton/husky/poller.py` | Reads the HuskyLens and reconnects |
| `src/arm_sim/arm.py` | Simulated arm, table and cube |
| `src/arm_sim/monitor.py` | Window with the classification results |
| `scripts/teach_husky.py` | Teaching program |
| `scripts/run_arm_sim.py` | Simulator program |
| `docs/design/` | Design notes |
