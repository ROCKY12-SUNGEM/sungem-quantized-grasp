"""Control a simulated Panda arm with webcam or HuskyLens gestures, the keyboard, or a built-in demo."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pybullet as p

from arm_sim.arm import ArmSim
from arm_sim.monitor import MonitorFeed
from arm_sim.sources import CascadeSource, HuskySource, WebcamSource
from hand_skeleton.console import say
from hand_skeleton.husky.hand_gate import HandShape
from hand_skeleton.husky.port import DEFAULT_PORT
from hand_skeleton.paths import HAND_SHAPE_PATH

DEMO = (("open_palm", 1.0), ("thumbs_down", 3.0), ("fist", 1.0), ("pointing_up", 2.0), ("none", 1.0))
FRAME_S = 1 / 30
CHECKED_SPEED = 0.08  # m/s. 손/웹캠 확인 때문에 늦게 멈추므로 천천히 움직임
KEYS_HELP = "arrows: move  u/j: up/down  o/c: open/close gripper  q: quit"


def apply_keys(arm: ArmSim, keys: dict[int, int]) -> str | None:
    """눌린 키를 적용하고 설명을 반환. 눌린 키가 없으면 None."""
    down = {k for k, state in keys.items() if state & p.KEY_IS_DOWN}
    if ord("o") in down:
        arm.command("open_palm")
        return "key: open"
    if ord("c") in down:
        arm.command("fist")
        return "key: close"

    def axis(plus: int, minus: int) -> int:
        return (plus in down) - (minus in down)

    move = (
        axis(p.B3G_UP_ARROW, p.B3G_DOWN_ARROW),
        axis(p.B3G_LEFT_ARROW, p.B3G_RIGHT_ARROW),
        axis(ord("u"), ord("j")),
    )
    if not any(move):
        return None
    arm.jog(*move)
    return "key: move"


def demo_gesture(elapsed: float) -> str | None:
    for gesture, seconds in DEMO:
        if elapsed < seconds:
            return gesture
        elapsed -= seconds
    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, epilog=KEYS_HELP)
    parser.add_argument("--port", default=DEFAULT_PORT, help="HuskyLens serial port")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--keyboard", action="store_true", help="Keyboard only, without HuskyLens")
    source.add_argument("--demo", action="store_true", help="Pick up the cube using a fixed gesture sequence")
    source.add_argument("--cascade", action="store_true", help="Confirm HuskyLens gestures with a webcam and MediaPipe")
    source.add_argument("--webcam", action="store_true", help="Webcam and MediaPipe only, without HuskyLens")
    parser.add_argument("--camera", type=int, default=None, help="Webcam number (default: find it)")
    parser.add_argument("--webcam-input", type=Path, help="Video or photo to use instead of the webcam")
    parser.add_argument("--log-jsonl", type=Path, help="Log every webcam decision to this file (appended)")
    parser.add_argument("--hand-shape", type=Path, default=HAND_SHAPE_PATH, help="Hand size limits file")
    parser.add_argument("--no-hand-check", action="store_true", help="Classify without first checking for a hand")
    parser.add_argument("--headless", action="store_true", help="No 3D window")
    parser.add_argument("--no-monitor", action="store_true", help="No classification or webcam picture windows")
    parser.add_argument("--duration", type=float, default=None, help="Stop after this many seconds")
    args = parser.parse_args()
    if not (args.cascade or args.webcam) and (args.webcam_input or args.log_jsonl):
        parser.error("--webcam-input and --log-jsonl need --webcam or --cascade")
    if args.webcam_input and not args.webcam_input.is_file():
        parser.error(f"{args.webcam_input} not found")
    return args


def main() -> int:
    args = parse_args()
    use_husky = not (args.keyboard or args.demo or args.webcam)
    if use_husky and not Path(args.port).exists():
        print(f"HuskyLens port {args.port} not found. Try --webcam, --keyboard or --demo.", file=sys.stderr)
        return 1

    shape: HandShape | None = None
    if use_husky and not (args.no_hand_check or args.cascade):
        try:
            shape = HandShape.load(args.hand_shape)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(
                f"No usable hand limits ({exc}). Run scripts/teach_husky.py --hand first, or use --no-hand-check.",
                file=sys.stderr,
            )
            return 1

    arm = ArmSim(gui=not args.headless)
    if shape is not None or args.cascade or args.webcam:
        arm.speed = CHECKED_SPEED
    show_windows = not (args.headless or args.no_monitor)
    source: HuskySource | CascadeSource | WebcamSource | None = None
    monitor: MonitorFeed | None = None
    try:
        if not args.headless:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.configureDebugVisualizer(p.COV_ENABLE_KEYBOARD_SHORTCUTS, 0)
            p.resetDebugVisualizerCamera(1.3, 50, -25, [0.4, 0, 0.2])
            say(f"Click the 3D window, then use {KEYS_HELP}")
        if args.webcam:
            source = WebcamSource(args.camera, args.webcam_input, args.log_jsonl, show=show_windows)
        elif args.cascade:
            source = CascadeSource(args.port, args.camera, args.webcam_input, args.log_jsonl)
        elif use_husky:
            source = HuskySource(args.port, shape)
        if source is not None and show_windows:
            monitor = MonitorFeed()

        label_id = -1
        shown = None
        elapsed = 0.0
        previous = time.monotonic()
        while p.isConnected(arm.client) and (args.duration is None or elapsed < args.duration):
            gesture = "none"
            if args.demo:
                step = demo_gesture(elapsed)
                if step is None:
                    break
                gesture = step
            elif source is not None:
                gesture = source.read()
                if monitor is not None:
                    monitor.send(source.state)
            arm.command(gesture)
            action = gesture

            if not args.headless:
                keys = p.getKeyboardEvents(physicsClientId=arm.client)
                if ord("q") in keys:
                    break
                action = apply_keys(arm, keys) or gesture

            if action != shown:
                shown = action
                say(action)
                if not args.headless:
                    label_id = p.addUserDebugText(
                        action, [0.4, 0, 0.75], [0.1, 0.1, 0.1], 1.6, replaceItemUniqueId=label_id
                    )

            if args.demo and args.headless:
                step_s = FRAME_S  # 실제 시간을 기다리지 않음
            else:
                time.sleep(max(0.0, FRAME_S - (time.monotonic() - previous)))
                now = time.monotonic()
                step_s = min(now - previous, 0.1)  # 화면이 멈췄다 돌아와도 팔이 튀지 않게 제한
                previous = now
            arm.advance(step_s)
            elapsed += step_s

        if args.demo:
            lifted = arm.cube_position()[2] > 0.1
            say("Cube lifted" if lifted else "Cube was not lifted")
            return 0 if lifted else 1
        return 0
    except KeyboardInterrupt:
        return 0
    except p.error as exc:
        if p.isConnected(arm.client):
            raise
        say(f"3D window closed ({exc})")
        return 0
    finally:
        if monitor is not None:
            monitor.close()
        if source is not None:
            source.close()
        arm.close()


if __name__ == "__main__":
    sys.exit(main())
