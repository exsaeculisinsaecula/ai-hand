"""시작 직후 동작: 자동 HOME 미루기 · 막힌 요청 되돌리기 (비상정지 스위치 확인 전)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller.handover import HandoverTask  # noqa: E402
from tests.test_handover import FakeLink  # noqa: E402


class BlockedLink(FakeLink):
    """GuardedLink 처럼: 막히면 False + block_reason."""

    def __init__(self, why):
        super().__init__()
        self.block_reason = why

    def send(self, cmd):
        self.sent.append(cmd)
        return False


class TaskStartupTests(unittest.TestCase):
    def test_home_first_sends_home_and_continues_to_receive(self):
        link = FakeLink()
        t = HandoverTask(link)
        t.home_first = True
        out = t.request("빨간 공 줘")
        self.assertTrue(out["ok"])
        self.assertEqual(link.sent[-1], "HOME")
        self.assertEqual(out["robot"], "HOME")
        self.assertFalse(t.home_first)
        t._on_rx("DONE,HOME")
        self.assertEqual(t.state, "RECEIVE")
        t.cancel()
        t._on_rx("DONE,HOME")
        out = t.request("파란 공 줘")                  # 다음부터는 원래대로 OPEN
        self.assertEqual(link.sent[-1], "OPEN")

    def test_blocked_request_returns_to_idle_with_reason(self):
        why = "비상정지 스위치를 아직 확인하지 못했습니다 (연결 안 됨: 어댑터를 찾을 수 없습니다 — USB 를 꽂으십시오)"
        t = HandoverTask(BlockedLink(why))
        out = t.request("빨간 공 줘")
        self.assertFalse(out["ok"])
        self.assertIn(why, out["reply"])
        self.assertEqual(t.state, "IDLE")
        self.assertIsNone(t.target)
        self.assertEqual(t.requests, 0)
        self.assertIn("—", t.message)



class RuntimeHomeTests(unittest.TestCase):
    """실물 로봇: 연결 직후 미뤄 둔 첫 HOME — 시작할 때 버튼이 눌려 있었으면 보내지 않고 첫 요청 때 HOME."""

    def _rt(self, home_blocked):
        import types
        import handover_app as app
        rt = app.Runtime.__new__(app.Runtime)
        link = FakeLink()
        rt.task = HandoverTask(link)
        rt.estop = types.SimpleNamespace(watchdog=lambda: None, latched=False, allow=lambda c: True,
                                         home_blocked=home_blocked)
        rt._home_pending = True
        return rt, link

    def test_normal_start_sends_home(self):
        rt, link = self._rt(home_blocked=False)
        rt._safety_step(True)
        self.assertEqual(link.sent, ["HOME"])
        self.assertFalse(rt.task.home_first)

    def _connect(self, latched=False, prearm=False, allow=True, home_blocked=False):
        rt, link = self._rt(home_blocked)
        rt._home_pending = False
        import threading
        import types
        rt.lock = threading.Lock()
        stops = []
        rt.estop = types.SimpleNamespace(latched=latched, home_blocked=home_blocked, allow=lambda c: allow,
                                         prearm_problem=lambda: prearm, robot_connected=lambda: stops.append("STOP"))
        rt.on_robot_connect()
        return rt, link, stops

    def test_connect_after_startup_release_does_not_auto_home(self):
        rt, link, stops = self._connect(home_blocked=True)
        self.assertEqual(link.sent, [])
        self.assertTrue(rt.task.home_first)

    def test_connect_during_prearm_problem_sends_stop_and_waits(self):
        rt, link, stops = self._connect(prearm=True, allow=False)
        self.assertEqual(stops, ["STOP"])
        self.assertEqual(link.sent, [])
        self.assertTrue(rt._home_pending)

    def test_connect_normal_sends_home(self):
        rt, link, stops = self._connect()
        self.assertEqual(link.sent, ["HOME"])

    def test_button_pressed_at_start_waits_for_request(self):
        rt, link = self._rt(home_blocked=True)
        rt._safety_step(True)
        self.assertEqual(link.sent, [])                 # 버튼을 풀었다고 로봇이 움직이지 않음
        self.assertTrue(rt.task.home_first)
        rt.task.request("빨간 공 줘")
        self.assertEqual(link.sent, ["HOME"])           # 첫 요청 = 손 펴기 + 펌웨어 정지 상태 풀기


if __name__ == "__main__":
    unittest.main()
