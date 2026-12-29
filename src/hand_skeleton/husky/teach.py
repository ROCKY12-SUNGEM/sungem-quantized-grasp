from __future__ import annotations

import sys
import termios
import time
from collections.abc import Callable, Iterable
from typing import Any

from .hand_gate import COLOR_ID, HandShape
from .gestures import is_other_mode
from .poller import CLASSIFY, COLOR, to_event
from ..types import HuskyEvent

PASS_RATE = 0.8
MAX_FALSE_RATE = 0.05  # 빈 화면에서 손으로 잘못 통과해도 되는 비율
SD_SLOTS = range(5)


class TeachError(RuntimeError):
    """학습을 계속할 수 없을 때 발생."""


def ask_user(prompt: str) -> str:
    """기다리는 동안 눌러 둔 Enter가 다음 질문의 답이 되지 않도록 버리고 묻는다."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    return input(prompt)


def _learned_count(lens: Any) -> int:
    try:
        return int(lens.learnedObjCount())
    except (IndexError, TypeError) as exc:  # huskylib는 읽기 실패 시 []를 다룸
        raise TeachError("HuskyLens did not report how many IDs it has learned") from exc


def _send(command: Callable[[], Any], sleep: Callable[[float], None], attempts: int = 12) -> bool:
    """실제 장치는 명령을 수행하고도 응답을 놓치거나 몇 초간 멈출 때가 있어, 반복해도 안전한 명령만 재시도 (약 20초)."""
    for attempt in range(attempts):
        if attempt:
            sleep(1.0)
        if command():
            return True
    return False


def _set_mode(lens: Any, mode: str, sleep: Callable[[float], None]) -> None:
    """사용자를 기다리는 동안 장치의 모드가 바뀔 수 있으므로 학습/측정 직전에 매번 호출."""
    if not _send(lambda: lens.algorthim(mode), sleep):
        raise TeachError(f"HuskyLens did not accept {mode}")
    sleep(0.7)


def _erase(lens: Any, mode: str, sleep: Callable[[float], None]) -> None:
    """현재 모드에서 학습한 내용을 모두 삭제."""
    _set_mode(lens, mode, sleep)
    if not _send(lens.forget, sleep):
        raise TeachError("HuskyLens did not accept the forget command")
    sleep(1.0)
    if _learned_count(lens):
        raise TeachError("HuskyLens still reports learned IDs after erasing")


class _ModeReader:
    """지정한 모드의 결과만 읽는다. 장치가 스스로 다른 모드로 바뀌면 되돌린 뒤 다시 읽는다."""

    def __init__(self, lens: Any, mode: str, say, sleep) -> None:
        self._lens = lens
        self._mode = mode
        self._say = say
        self._sleep = sleep

    def read(self) -> HuskyEvent:
        for _ in range(5):
            event = self._next_event()
            if not event.blocks or is_other_mode(event) == (self._mode != CLASSIFY):
                return event
            self._say("  HuskyLens changed mode by itself; switching back")
            _set_mode(self._lens, self._mode, self._sleep)
        name = "Object Classification" if self._mode == CLASSIFY else "Color Recognition"
        raise TeachError(f"HuskyLens does not stay in {name}")

    def _next_event(self) -> HuskyEvent:
        """늦게 온 명령 응답(문자열)과 읽기 실패는 "검출 없음"으로 세지 않고 다시 읽는다."""
        for _ in range(12):
            result = self._lens.requestAll()
            if isinstance(result, list) and getattr(self._lens, "checkOnceAgain", True):
                return to_event(result)
            self._sleep(0.5)
        raise TeachError("HuskyLens stopped sending readings")

    def color_sizes(self) -> list[tuple[int, int]]:
        return [(b["w"], b["h"]) for b in self.read().blocks if b["id"] == COLOR_ID]


def _learn(lens: Any, id_: int, name: str, samples: int, ask, say, sleep) -> None:
    ask(f"\nShow '{name}' (ID {id_}) and press Enter, then slowly vary angle and distance... ")
    _set_mode(lens, CLASSIFY, sleep)
    say("  learning, keep showing it...")
    reader = _ModeReader(lens, CLASSIFY, say, sleep)
    for _ in range(samples):
        reader.read()  # 다른 모드에 학습되지 않도록 매번 확인
        if not _send(lambda: lens.learn(id_), sleep):
            raise TeachError(f"HuskyLens did not accept a sample of '{name}'")
        sleep(0.3)
    say(f"  took {samples} samples")


def _measure(lens: Any, id_: int, name: str, readings: int, ask, say, sleep) -> float:
    ask(f"\nTest: show '{name}' and press Enter, then hold it... ")
    _set_mode(lens, CLASSIFY, sleep)
    say("  testing, keep holding it...")
    reader = _ModeReader(lens, CLASSIFY, say, sleep)
    hits = 0
    for _ in range(readings):
        hits += any(b["id"] == id_ for b in reader.read().blocks)
        sleep(0.1)
    rate = hits / readings
    say(f"  {name}: {rate:.0%} correct {'(OK)' if rate >= PASS_RATE else '(WEAK)'}")
    return rate


def teach(
    lens: Any,
    names: dict[int, str],
    ask: Callable[[str], str] = ask_user,
    say: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    samples: int = 15,
    readings: int = 20,
    start_id: int = 1,
) -> dict[str, float]:
    """제스처를 차례로 학습시키고 {제스처 이름: 정답률}을 반환."""
    _set_mode(lens, CLASSIFY, sleep)
    sleep(1.5)

    learned = _learned_count(lens)
    if start_id > 1:
        if not start_id - 1 <= learned <= len(names):
            raise TeachError(f"Cannot resume from ID {start_id}: HuskyLens has {learned} learned IDs")
        say(f"Resuming from ID {start_id}; keeping the gestures before it.")
    elif learned:
        answer = ask(
            f"HuskyLens already has {learned} learned ID(s) in Object Classification. "
            "Type 'erase' to delete them and continue: "
        )
        if answer.strip().lower() != "erase":
            raise TeachError("Stopped. Nothing was erased.")
        _erase(lens, CLASSIFY, sleep)

    for id_, name in names.items():
        if id_ < start_id:
            continue
        _learn(lens, id_, name, samples, ask, say, sleep)
    sleep(0.5)
    learned = _learned_count(lens)
    if learned != len(names):
        # 실제 장치는 5개만 배운 뒤에도 239개로 답한 적이 있어, 개수 대신 아래의 시험으로 판단
        say(f"Note: HuskyLens reports {learned} learned IDs instead of {len(names)}. The test below shows if it worked.")

    for id_, name in names.items():
        if not _send(lambda: lens.setCustomName(name, id_), sleep):
            say(f"Warning: HuskyLens did not accept the screen name '{name}'")

    results: dict[str, float] = {}
    for id_, name in names.items():
        results[name] = _measure(lens, id_, name, readings, ask, say, sleep)
        while results[name] < PASS_RATE:
            if ask(f"Teach '{name}' again with more samples? [y/N] ").strip().lower() != "y":
                break
            _learn(lens, id_, name, samples, ask, say, sleep)
            results[name] = _measure(lens, id_, name, readings, ask, say, sleep)

    slot = ask("\nSave to SD card? Enter slot 0-4 (overwrites that slot), or just Enter to skip: ").strip()
    if slot in {str(s) for s in SD_SLOTS}:
        if lens.saveModelToSDCard(int(slot)):
            say(f"Save to slot {slot} requested. Check the HuskyLens screen: it shows any SD card error only there.")
        else:
            say("Warning: HuskyLens did not confirm the save")
    elif slot:
        say(f"'{slot}' is not a slot from 0 to 4; not saved")
    return results


def teach_hand(
    lens: Any,
    gestures: Iterable[str],
    ask: Callable[[str], str] = ask_user,
    say: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    readings: int = 30,
) -> HandShape:
    """피부색을 학습시키고, 손과 빈 화면을 측정해 손 크기 한계를 반환."""
    gestures = list(gestures)
    _set_mode(lens, COLOR, sleep)
    sleep(1.5)
    if _learned_count(lens):
        answer = ask("HuskyLens already has a learned color. Type 'erase' to delete it and continue: ")
        if answer.strip().lower() != "erase":
            raise TeachError("Stopped. The learned color was not erased.")
        _erase(lens, COLOR, sleep)

    while True:
        ask("\nHold your open palm so it covers the + in the middle of the HuskyLens screen, then press Enter... ")
        say("  learning, keep your palm there...")
        _set_mode(lens, COLOR, sleep)
        if not _send(lambda: lens.learn(COLOR_ID), sleep):
            raise TeachError("HuskyLens did not accept the color")
        sleep(1.0)
        reader = _ModeReader(lens, COLOR, say, sleep)
        seen = 0
        for _ in range(10):
            seen += bool(reader.color_sizes())
            sleep(0.1)
        say(f"  palm color seen in {seen} of 10 readings")
        shape, problem = None, "the learned color was not seen on your palm (try more light)"
        if seen >= 5:
            shape, problem = _measure_hand(lens, gestures, ask, say, sleep, readings)
        if not problem:
            return shape
        say(f"\nProblem: {problem}")
        if ask("Press Enter to teach the color again, or type q to stop: ").strip().lower() in ("q", "n"):
            raise TeachError(f"Hand check not saved: {problem}")
        _erase(lens, COLOR, sleep)


def _measure_hand(lens, gestures, ask, say, sleep, readings) -> tuple[HandShape | None, str]:
    reader = _ModeReader(lens, COLOR, say, sleep)
    seen: dict[str, list[tuple[int, int] | None]] = {}
    for name in gestures:
        ask(f"\nShow '{name}' where you will use it, press Enter, then move it slowly... ")
        _set_mode(lens, COLOR, sleep)
        say("  measuring, keep moving it...")
        seen[name] = []
        for _ in range(readings):
            seen[name].append(max(reader.color_sizes(), key=lambda s: s[0] * s[1], default=None))
            sleep(0.1)
    ask("\nTake your hand away, stay where you normally are, and press Enter... ")
    _set_mode(lens, COLOR, sleep)
    say("  measuring the empty scene...")
    empty = []
    for _ in range(readings):
        empty.append(reader.color_sizes())
        sleep(0.1)

    sizes = [size for found in seen.values() for size in found if size]
    if not sizes:
        return None, "the color was never seen on your hand"
    shape = HandShape.from_sizes(sizes)
    say(f"\n  hand size: width {shape.w}, height {shape.h}, width/height {shape.aspect}")
    weak = []
    for name, found in seen.items():
        rate = sum(bool(size) and shape.fits(*size) for size in found) / readings
        say(f"  {name}: hand found {rate:.0%} {'(OK)' if rate >= PASS_RATE else '(WEAK)'}")
        if rate < PASS_RATE:
            weak.append(name)
    false_rate = sum(any(shape.fits(*size) for size in found) for found in empty) / readings
    say(f"  empty scene: mistaken for a hand {false_rate:.0%} {'(OK)' if false_rate <= MAX_FALSE_RATE else '(BAD)'}")
    problems = []
    if weak:
        problems.append(f"the hand was often missed for {', '.join(weak)} (try more light, and teach the color again)")
    if false_rate > MAX_FALSE_RATE:
        problems.append("the background also looks like a hand (use a plain one that is not skin-colored)")
    return (None, "; ".join(problems)) if problems else (shape, "")
