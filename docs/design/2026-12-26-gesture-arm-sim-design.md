# HuskyLens gestures control a simulated arm

**Why:** try gesture control safely in PyBullet before any real arm.

**Gestures:** open palm opens the gripper, fist closes it, pointing up raises the arm, thumbs down lowers it.
No hand, an unknown ID or a lost connection stops the arm. A closed gripper keeps gripping so it does not drop its load.

**Parts:** `src/arm_sim/arm.py` (Panda, table, cube, limits), `scripts/run_arm_sim.py` (HuskyLens, keyboard, demo).
Keyboard also covers sideways and forward/back, which have no gesture.

**Approaches:** gestures through Object Classification (chosen by the user); printed tags with position (likely
steadier, not chosen); both.

**Constraints:** PyBullet has no Python 3.12 wheel, so it uses `.venv-sim` (3.11).

**Not included:** ROS 2, Gazebo, real motors, webcam input.
