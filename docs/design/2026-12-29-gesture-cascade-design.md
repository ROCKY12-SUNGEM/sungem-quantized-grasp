# Confirm HuskyLens gestures with a webcam

**Why:** the HuskyLens flickers, and also reports a steady open palm when nothing is there. The arm must not move on a
wrong gesture.

**Behaviour:** the webcam must confirm every gesture before the arm acts: 2 pictures in a row if the HuskyLens agrees,
3 if it does not. Checks run back to back until settled, then every 0.5 s. A change in the HuskyLens result (flicker,
`None`, new gesture) starts continuous checks again. One different or unsure picture stops the arm, and so does a
webcam result older than 1.2 s. If the HuskyLens is lost, the webcam decides alone.

**Approaches:** check flicker and steady readings (chosen); check only flicker and `None` (lets the false open palm
through); webcam only (simpler, uses more CPU).

**Constraints:** MediaPipe and PyBullet need different Python versions, so the webcam runs as a separate process.

**Not included:** ROS 2, Edge TPU, training a new model, a real arm.
