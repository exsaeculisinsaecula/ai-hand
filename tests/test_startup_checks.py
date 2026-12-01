"""시작 직후 동작(자동 HOME 미루기 · 막힌 요청 되돌리기)과 신호등 상태 점검 창(health_checks)."""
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

def base_snap(**kw):
    snap = {
        "state": "IDLE", "stopped": False, "tone": "pass", "message": "대기 중 — 받을 공을 입력하십시오.",
        "is_mock": False,
        "robot": {"status": "connected", "port": "COM4", "fw": "5-go", "fw_warning": ""},
        "estop": {"paired": True, "input": "closed", "armed": True, "latched": False, "lines": "GND→GPIO17",
                  "detail": "버튼 풀림 · 회로 정상", "reset_ready": True, "reset_why": "", "reason": ""},
        "camera": {"index": 1, "off": False, "error": "", "fps": 17.0, "running": True},
        "views": [],
        "vlm": {"online": True, "model": "gemma3:4b", "note": ""},
    }
    snap.update(kw)
    return snap


class HealthCheckTests(unittest.TestCase):
    def setUp(self):
        import handover_app as app
        self.hc = app.health_checks

    def by_key(self, snap):
        return {c["key"]: c for c in self.hc(snap)}

    def test_all_ok(self):
        checks = self.hc(base_snap())
        self.assertTrue(all(c["level"] == "ok" for c in checks), checks)
        for c in checks:
            self.assertEqual(set(c), {"key", "name", "level", "state", "why", "fix"})

    def test_every_problem_has_reason_and_fix(self):
        snaps = [
            base_snap(estop={"paired": True, "input": "absent", "armed": False, "latched": False,
                             "detail": "GPIO 를 열 수 없습니다 (ModuleNotFoundError) — gpiozero 를 설치하십시오"}),
            base_snap(estop={"paired": True, "input": "open", "armed": True, "latched": True, "reason": "비상정지 버튼이 눌렸습니다",
                             "reset_ready": False, "reset_why": "비상정지 버튼이 눌려 있습니다 — 버튼을 돌려서 푸십시오"}),
            base_snap(estop={"paired": False, "input": "unpaired", "latched": False}),
            base_snap(robot={"status": "disconnected"}),
            base_snap(robot={"status": "no_response", "last_rx_s": 9.0}),
            base_snap(robot={"status": "connected", "fw_warning": "펌웨어 v4 (최신 v5 아님)"}),
            base_snap(camera={"index": 1, "off": False, "error": "카메라 1번이 연결되지 않았습니다 — USB 웹캠을 꽂으십시오",
                              "running": False}),
            base_snap(camera={"index": 1, "off": True}),
            base_snap(views=[{"slot": 2, "ok": False, "off": False, "error": "카메라 3번이 연결되지 않았습니다"}]),
            base_snap(vlm={"online": False, "note": "Ollama 에 연결할 수 없습니다 (URLError) — Ollama 를 켜십시오"}),
            base_snap(vlm={"online": False, "note": "--no-vlm"}),
            base_snap(stopped=True, tone="warn", message="비상 정지 — 현재 자세 유지. 확인 후 대기 복귀하십시오."),
            base_snap(tone="warn", message="로봇 오류(ERR,ARG): 명령 값이 잘못됐습니다 — 대시보드를 다시 켜십시오"),
            base_snap(is_mock=True),
        ]
        for snap in snaps:
            for c in self.hc(snap):
                if c["level"] != "ok":
                    self.assertTrue(c["why"], c)
                    self.assertTrue(c["fix"], c)

    def test_prearm_switch_problem_is_red_but_says_no_popup(self):
        c = self.by_key(base_snap(estop={"paired": True, "input": "absent", "armed": False, "latched": False,
                                         "detail": "어댑터를 찾을 수 없습니다 — 어댑터 USB 를 꽂으십시오"}))["estop"]
        self.assertEqual(c["level"], "stop")
        self.assertIn("확인 전", c["state"])
        self.assertIn("막힙니다", c["why"])
        self.assertEqual(c["fix"], "어댑터 USB 를 꽂으십시오")

    def test_latched_ready_tells_how_to_release(self):
        c = self.by_key(base_snap(estop={"paired": True, "input": "closed", "armed": True, "latched": True,
                                         "reason": "PC 비상 정지", "reset_ready": True}))["estop"]
        self.assertEqual(c["level"], "stop")
        self.assertIn("정지 해제", c["fix"])

    def test_every_camera_listed_with_disconnect_state(self):
        snap = base_snap(view_order=["hand", "2", "3", "4"],
                         camera={"index": 1, "off": False, "error": "", "fps": 15.0, "running": True},
                         views=[{"slot": 2, "src": 2, "ok": False, "off": False, "error": "카메라 연결 끊김 — USB 카메라를 꽂으면 자동으로 연결됩니다"},
                                {"slot": 3, "src": 3, "ok": True, "off": False, "error": "", "fps": 12.0}])
        cams = [c for c in self.hc(snap) if c["name"].startswith("카메라")]
        self.assertEqual([c["name"] for c in cams], ["카메라 CAM 1", "카메라 CAM 2", "카메라 CAM 3"])
        self.assertEqual([c["state"] for c in cams], ["정상", "연결 끊김", "정상"])
        self.assertEqual(cams[1]["fix"], "USB 카메라를 꽂으면 자동으로 연결됩니다")
        self.assertNotIn("손 카메라", str(self.hc(snap)))
        self.assertNotIn("USB 웹캠(", str(self.hc(snap)))

    def test_task_stopped_without_estop_latch(self):
        checks = self.by_key(base_snap(stopped=True, tone="warn", message="OPEN 명령에 로봇이 10초 동안 답하지 않아 정지했습니다 — 서보 전원을 확인하십시오"))
        self.assertEqual(checks["task_stop"]["level"], "stop")
        self.assertEqual(checks["task_stop"]["fix"], "서보 전원을 확인하십시오")


if __name__ == "__main__":
    unittest.main()
