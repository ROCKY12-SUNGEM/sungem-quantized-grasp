"""teach_husky.py 진행 순서 테스트 (시뮬레이터 사용, 실제 장치는 건드리지 않음)."""
import os
import pty
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hand_skeleton.husky import teach as husky_teach
from hand_skeleton.husky.teach import TeachError, teach

NAMES = {1: "fist", 2: "no_hand"}
OK = "Knock Recieved"


class FakeLens:
    def __init__(self, learned=0, misread=0, learn_reply=OK):
        self.ids = set(range(1, learned + 1))
        self.misread = misread  # 이 횟수만큼 잘못된 ID를 응답
        self.learn_reply = learn_reply
        self.scene = None
        self.log = []
        self.mode = None
        self.leave_mode_after = None  # 이 횟수만큼 학습한 뒤 장치가 스스로 색 모드로 바뀜
        self.wrong_mode_samples = 0

    def algorthim(self, name):
        self.log.append(("mode", name))
        self.mode = name
        return OK

    def learnedObjCount(self):
        return len(self.ids)

    def forget(self):
        self.log.append(("forget",))
        self.ids.clear()
        return OK

    def learn(self, id_):
        self.log.append(("learn", id_))
        self.wrong_mode_samples += self.mode != "ALGORITHM_OBJECT_CLASSIFICATION"
        if self.leave_mode_after is not None and self.log.count(("learn", id_)) == self.leave_mode_after:
            self.mode, self.leave_mode_after = "ALGORITHM_COLOR_RECOGNITION", None
        if self.learn_reply:
            self.ids.add(id_)
        return self.learn_reply

    def setCustomName(self, name, id_):
        self.log.append(("name", id_, name))
        return OK

    def saveModelToSDCard(self, slot):
        self.log.append(("save", slot))
        return OK

    def requestAll(self):
        id_ = self.scene
        if self.mode != "ALGORITHM_OBJECT_CLASSIFICATION":
            return [SimpleNamespace(type="BLOCK", ID=1, x=45, y=50, width=28, height=28)]
        if self.misread and any(entry[0] == "name" for entry in self.log):  # 시험 단계에서만
            self.misread -= 1
            id_ = 99
        return [SimpleNamespace(type="BLOCK", ID=id_, x=160, y=112, width=224, height=224)]


def run(lens, erase="erase", again="n", slot="", start_id=1):
    said = []

    def ask(prompt):
        said.append(prompt)
        if "erase" in prompt:
            return erase
        if "slot" in prompt:
            return slot
        if "Teach" in prompt and "again" in prompt:
            return again
        lens.scene = next(i for i, n in NAMES.items() if n in prompt)
        return ""

    result = teach(lens, NAMES, ask=ask, say=said.append, sleep=lambda _s: None, samples=3, readings=10,
                   start_id=start_id)
    return result, "\n".join(said)


class TeachTest(unittest.TestCase):
    def kinds(self, lens):
        return [entry[0] for entry in lens.log]

    def test_existing_learning_is_kept_unless_confirmed(self):
        for answer in ("", "y", "no"):
            lens = FakeLens(learned=1)
            with self.subTest(answer), self.assertRaises(TeachError):
                run(lens, erase=answer)
            self.assertEqual(self.kinds(lens), ["mode"])

    def test_teaches_samples_then_names_each_gesture(self):
        lens = FakeLens(learned=1)
        result, _ = run(lens)
        self.assertEqual(result, {"fist": 1.0, "no_hand": 1.0})
        self.assertEqual(
            [entry for entry in lens.log if entry[0] != "mode"],
            [("forget",)]
            + [("learn", 1)] * 3 + [("learn", 2)] * 3
            + [("name", 1, "fist"), ("name", 2, "no_hand")],
        )

    def test_nothing_learned_means_no_erase(self):
        lens = FakeLens()
        run(lens)
        self.assertNotIn("forget", self.kinds(lens))

    def test_mode_is_set_right_before_learning(self):
        lens = FakeLens()
        run(lens)
        for id_ in NAMES:
            first = lens.log.index(("learn", id_))
            self.assertEqual(lens.log[first - 1], ("mode", "ALGORITHM_OBJECT_CLASSIFICATION"))

    def test_extra_enter_presses_do_not_answer_the_next_question(self):
        pid, fd = pty.fork()
        if pid == 0:  # 자식: 눌러 둔 Enter가 쌓인 뒤에 질문
            import time
            print("READY", flush=True)
            time.sleep(0.5)
            print("GOT", repr(husky_teach.ask_user("question? ")), flush=True)
            os._exit(0)
        out = b""
        while b"READY" not in out:
            out += os.read(fd, 1000)
        os.write(fd, b"\n\n\n")
        while b"question?" not in out:
            out += os.read(fd, 1000)
        os.write(fd, b"real\n")
        while b"GOT" not in out or not out.endswith(b"\n"):
            out += os.read(fd, 1000)
        os.waitpid(pid, 0)
        os.close(fd)
        self.assertIn(b"GOT 'real'", out)

    def test_mode_change_between_samples_is_corrected(self):
        lens = FakeLens()
        lens.leave_mode_after = 1
        _, said = run(lens)
        self.assertEqual(lens.wrong_mode_samples, 0)
        self.assertIn("changed mode", said)

    def test_one_lost_reply_while_erasing_does_not_stop(self):
        lens = FakeLens(learned=1)
        real, replies = lens.forget, iter([[]])
        lens.forget = lambda: (real(), next(replies, OK))[1]
        self.assertEqual(run(lens)[0]["fist"], 1.0)

    def test_late_replies_and_failed_reads_are_read_again(self):
        lens = FakeLens()
        lens.checkOnceAgain = True
        real, bad = lens.requestAll, [OK, [], OK, []]

        def request():
            if bad and lens.mode and lens.log.count(("name", 2, "no_hand")):  # 시험 단계에서만
                reply = bad.pop()
                lens.checkOnceAgain = isinstance(reply, str)  # huskylib는 읽기 실패 때 False로 남김
                return reply
            lens.checkOnceAgain = True
            return real()

        lens.requestAll = request
        self.assertEqual(run(lens)[0], {"fist": 1.0, "no_hand": 1.0})
        self.assertEqual(bad, [])

    def test_odd_learned_count_is_only_a_note_when_the_test_passes(self):
        lens = FakeLens()
        lens.learnedObjCount = lambda: 239 if lens.ids else 0
        result, said = run(lens)
        self.assertEqual(result, {"fist": 1.0, "no_hand": 1.0})
        self.assertIn("239", said)

    def test_rejected_learn_command_stops(self):
        with self.assertRaisesRegex(TeachError, "fist"):
            run(FakeLens(learn_reply=[]))

    def test_one_lost_reply_does_not_stop_teaching(self):
        lens = FakeLens()
        real_learn, replies = lens.learn, iter([[]])  # 첫 응답만 유실
        lens.learn = lambda id_: (real_learn(id_), next(replies, OK))[1]
        result, _ = run(lens)
        self.assertEqual(result, {"fist": 1.0, "no_hand": 1.0})

    def test_long_silence_is_waited_out(self):
        lens = FakeLens()
        real_learn, silent = lens.learn, [None] * 8
        lens.learn = lambda id_: [] if silent and silent.pop() is None else real_learn(id_)
        result, _ = run(lens)
        self.assertEqual(result["fist"], 1.0)

    def test_resume_keeps_earlier_gestures(self):
        for learned in (1, 2):  # 2: 중단된 제스처가 일부만 학습된 경우
            lens = FakeLens(learned=learned)
            with self.subTest(learned):
                result, said = run(lens, start_id=2)
                self.assertNotIn("forget", self.kinds(lens))
                self.assertNotIn("erase", said)
                self.assertEqual([e for e in lens.log if e[0] == "learn"], [("learn", 2)] * 3)
                self.assertEqual(set(result), {"fist", "no_hand"})

    def test_resume_refuses_when_ids_do_not_fit(self):
        for learned in (0, 539):
            lens = FakeLens(learned=learned)
            with self.subTest(learned), self.assertRaisesRegex(TeachError, "resume"):
                run(lens, start_id=2)
            self.assertEqual(self.kinds(lens), ["mode"])

    def test_weak_gesture_can_be_taught_again_and_retested(self):
        lens = FakeLens(misread=5)
        result, said = run(lens, again="y")
        self.assertIn("fist: 50%", said)
        self.assertEqual(lens.log.count(("learn", 1)), 6)
        self.assertEqual(result["fist"], 1.0)

    def test_weak_gesture_is_reported_when_not_taught_again(self):
        result, _ = run(FakeLens(misread=5), again="n")
        self.assertEqual(result["fist"], 0.5)

    def test_sd_card_is_written_only_to_a_chosen_valid_slot(self):
        for slot, expected in (("", []), ("9", []), ("x", []), ("2", [("save", 2)])):
            lens = FakeLens()
            with self.subTest(slot):
                run(lens, slot=slot)
                self.assertEqual([e for e in lens.log if e[0] == "save"], expected)


if __name__ == "__main__":
    unittest.main()
