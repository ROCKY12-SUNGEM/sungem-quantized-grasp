# Project summary: gesture-controlled robot arm

Status on 2026-12-29.

**Goal:** control a robot arm with hand gestures, in a PyBullet simulator before any real arm.

**Where it stands:** a live webcam controls the simulated arm. The HuskyLens is too unreliable at reading bare hands, so
the recommended mode uses the webcam alone. All four gestures have controlled the arm with a live hand.

## What has been done

| Date | Step | Result |
|---|---|---|
| Dec 16-20 | Set up separate Python environments and read the HuskyLens over USB | Works at 9600 baud. It sends detections, not video |
| Dec 25 | Added gesture recognition with MediaPipe | Recognizes the test photos |
| Dec 26 | Built the simulated arm and connected the HuskyLens gestures | The arm works; 30 gesture changes in 50 s |
| Dec 26-27 | Added a skin-color hand check on the HuskyLens | Works with a fake HuskyLens; teaching the color failed twice on the real one |
| Dec 29 | Added the webcam cascade and reorganized the project | Works with recorded pictures |
| Dec 29 | Taught the HuskyLens again and ran the cascade with a live webcam (Logitech C922) | The webcam moved the arm; the HuskyLens reported fist almost all the time |
| Dec 29 | Added the webcam-only mode | Works without the HuskyLens; shows the live picture and the results |
| Dec 29 | Tried printed AprilTag cards for the HuskyLens | Built, then dropped and removed before trying real cards |

## Gestures

| Gesture | Arm |
|---|---|
| Open palm | Opens the gripper |
| Fist | Closes the gripper |
| Pointing up | Raises the arm |
| Thumbs down | Lowers the arm |
| No hand, or unsure | Stops the arm; the gripper stays as it is |

## How the webcam-only mode works

The webcam checks pictures continuously. The arm acts after 3 matching pictures in a row, and stops at the first
different or unsure one, or if the webcam stops answering for 1.2 s. The HuskyLens is not used and can be unplugged.

Two windows open beside the arm: **Webcam** shows the live picture, the hand points, what is seen and what the arm is
doing; **Gesture classification** shows the latest results. `--no-monitor` hides both.

## How the webcam cascade works

1. The HuskyLens reads gestures all the time and is the fast first guess.
2. The webcam must confirm a gesture before the arm acts: 2 pictures in a row if both agree, 3 if they do not.
3. If the HuskyLens flickers, drops to `None` or changes, the webcam checks continuously until its own answer is
   steady. After that it checks every 0.5 s.
4. One different or unsure picture stops the arm. So does a webcam that disconnects or stops answering for 1.2 s.

The webcam also checks steady HuskyLens results, because flicker is not the only problem: the HuskyLens can report open
palm for a long time when no hand is there.

## Cascade results on 2026-12-29

A 32-second run used the real HuskyLens. A video made from two hand photos and blank pictures replaced the webcam, so
the two cameras were not looking at the same thing.

- The HuskyLens reported open palm in every steady reading.
- The webcam side overruled it in 55 of 68 checks. In the other 13, the HuskyLens had no steady result.
- The arm received only the gestures in the video, and stopped during the blank parts.

A later live run with the C922 lasted 30 minutes, mostly with no hand in view. The HuskyLens reported fist in 3,323 of
3,325 checks, whatever the webcam saw. The arm followed only the webcam.

MediaPipe takes about 80 ms per picture on this computer when it looks for one hand, and about 165 ms for two. The
cascade uses one.

## Accuracy

`compare_cameras.py` asks for each gesture and for no hand, twice, in random order. It records 4 seconds after SPACE is
pressed and scores both cameras at the same moment, using the gestures the arm would get. It shows an example photo and
warns if the hand is missing, cut off or too close.

Best measurement, 2026-12-29 (352 samples, one person, one place):

| Shown | MediaPipe | HuskyLens |
|---|---|---|
| Pointing up | 100% | 1% |
| Fist | 100% | 100% |
| No hand | 100% | 0% |
| Thumbs down | 90% | 0% |
| Open palm | 87% | 3% |
| **Average** | **95%** | **21%** |

- MediaPipe never took one gesture for another: all 16 mistakes were "none", which stops the arm.
- The HuskyLens reported fist in 349 of 352 samples, so its 100% for fist is not real recognition.
- Fists must show the fingers. With the knuckles facing the webcam, MediaPipe found the hand but missed the fist in all
  53 pictures of an earlier run.
- Two earlier runs scored MediaPipe 80% and 27%. They are not comparable: the test did not yet wait for the person, and
  the hand often did not match the request.

**Real task:** a replay of the log shows the four gestures picking up the cube with the webcam alone. The arm stopped once by
itself, probably because another program slowed the computer and pictures arrived too late.

Each run is saved in `logs/`, which stays on the computer and is not part of the repository: it holds camera pictures.

## Limits

- Live testing has been short (a few minutes in webcam-only mode), and accuracy was measured with one person in one place.
- The webcam makes the final decision. The HuskyLens only makes checks start sooner and confirms with one picture less.
  In the live run it did not help, which is why the webcam-only mode exists.
- The Coral accelerator is not used: there is no Edge TPU hand model in the project, and speed is not the main problem.
  The stick itself works. The installed driver (October 2022) runs models with `tflite-runtime` 2.8 to 2.11 on Python
  3.9, but fails or crashes with LiteRT 2.4.1. Google's MobileNet V2 took 3 ms on it, against 18 ms
  on the processor.
- MediaPipe uses one processor core and takes about 77 ms per picture. Its Python package offers no thread setting, and
  its GPU option does not work here.

## Next steps

1. Decide whether thumbs up should raise the arm too; it was shown by mistake instead of pointing up.
2. Test with more people, other rooms and other light.
3. Keep the HuskyLens only if it can be taught to tell the gestures apart.
