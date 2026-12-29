# Check for a hand before classifying a gesture

**Why:** Object Classification always picks the closest gesture, even when nothing is in front of the camera.

**Behaviour:** wait in Color Recognition. Only when a box of the learned skin color has a hand-like size and
proportions for 3 readings in a row, switch to Object Classification for about 0.6 s, then check for the hand again.
No hand means gesture `none` immediately, so the arm stops. The arm moves at 0.08 m/s because it reacts later.

**Teaching:** `scripts/teach_husky.py --hand` learns the skin color, measures all gestures and the empty scene, and
saves the limits to `config/hand_shape.json`. It refuses to save if the empty scene also passes as a hand.
"No hand" is no longer taught as a gesture.

**Approaches:** color gate on the HuskyLens (chosen by the user); teaching "no hand" as a class (tried, never
recognized live); webcam (not chosen).

**Limits:** "shape" is only the size and proportions of the color box. Faces, arms and wood can pass. It does not
stop one gesture being mistaken for another.
