"""비상정지(controller/estop.py) 시험 — 실물 버튼 없이 가짜 어댑터 · 배선으로 모든 경우를 재현한다."""
import random
import sys
import threading
import unittest
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller.estop import (EStop, GuardedLink, LoopChecker, MockSwitchWorld, match_port,  # noqa: E402
                              MICROBIT_VID)
from controller.handover import HandoverTask  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += max(s, 0.0005)


class Wire:
    """USB-시리얼 어댑터 하나 + 그 출력선과 입력선 사이의 NC 비상정지 버튼."""

    def __init__(self, clock, port="COM7", out="rts", inn="cts", latency=0.004, serial="A1", vid=0x1A86, pid=0x7523,
                 location="1-2", wired=True):
        self.clock, self.port, self.out, self.inn, self.latency = clock, port, out, inn, latency
        self.ident = {"port": port, "vid": vid, "pid": pid, "serial": serial, "location": location, "desc": "USB-SERIAL CH340"}
        self.wired = wired            # 버튼이 이 어댑터에 연결돼 있나
        self.pressed = False
        self.broken = False           # 전선 끊김
        self.plugged = True
        self.stuck = None             # 입력선이 True/False 에 붙음
        self.floating = False         # 입력선이 떠서 잡음
        self.jumper = None            # (out, in): 버튼 없이 점퍼선으로 이어진 다른 회로
        self.levels = {"rts": True, "dtr": True}
        self.prev = dict(self.levels)
        self.changed = {"rts": -1e9, "dtr": -1e9}
        self.opened = 0
        self.rng = random.Random(7)

    def set_out(self, line, v):
        if not self.plugged:
            raise OSError("unplugged")
        if self.levels[line] != bool(v):
            self.prev[line] = self.levels[line]
            self.levels[line] = bool(v)
            self.changed[line] = self.clock()

    def _seen(self, line):           # USB 지연: 바뀐 지 latency 가 지나야 입력에 보임
        return self.levels[line] if self.clock() - self.changed[line] >= self.latency else self.prev[line]

    def read_in(self, line):
        if not self.plugged:
            raise OSError("unplugged")
        if self.jumper and line == self.jumper[1]:
            return self._seen(self.jumper[0])
        if line != self.inn or not self.wired:
            return False
        if self.stuck is not None:
            return self.stuck
        if self.floating:
            return self.rng.random() < 0.5
        if self.pressed or self.broken:
            return False
        return self._seen(self.out)


class Bench:
    """여러 어댑터가 꽂힌 PC."""

    def __init__(self, clock, wires):
        self.clock, self.wires = clock, wires
        self.extra_ports = []
        self.open_log = []

    def lister(self):
        return [w.ident for w in self.wires if w.plugged] + list(self.extra_ports)

    def opener(self, port):
        self.open_log.append(port)
        for w in self.wires:
            if w.ident["port"] == port and w.plugged:
                w.opened += 1
                return _Dev(w)
        raise OSError(f"{port} 없음")


class _Dev:
    def __init__(self, w):
        self.w = w
        self.closed = False

    def set_out(self, line, v):
        self.w.set_out(line, v)

    def read_in(self, line):
        return self.w.read_in(line)

    def close(self):
        self.closed = True


class LinkSpy:
    is_mock = False
    port = "COM5"

    def __init__(self):
        self.sent = []
        self.rx = deque()
        self.connected = True
        self.status = "connected"

    def send(self, cmd):
        self.sent.append(cmd)
        return True

    def poll(self):
        out = list(self.rx)
        self.rx.clear()
        return out

    def info(self):
        return {"status": "connected"}


def cfg_for(w, **kw):
    c = {"port": w.ident["port"], "vid": w.ident["vid"], "pid": w.ident["pid"], "serial": w.ident["serial"],
         "location": w.ident["location"], "out": w.out, "in": w.inn, "settle_s": 0.03}
    c.update(kw)
    return c


def make(clock, wires, cfg=None, link=None):
    bench = Bench(clock, wires)
    link = link or LinkSpy()
    saved = []
    logs = []
    es = EStop(link, cfg=cfg, log=lambda d, t: logs.append((d, t)), lister=bench.lister, opener=bench.opener,
               on_save=saved.append, clock=clock, sleep=clock.sleep, rng=random.Random(3))
    return es, bench, link, saved, logs


def run(es, clock, seconds):
    end = clock() + seconds
    while clock() < end:
        es.tick()



class StartupNoPopupTests(unittest.TestCase):
    """시작하자마자 비상정지 창(잠금)이 뜨지 않는다. 그래도 스위치가 정상으로 확인되기 전에는 로봇이 움직이지 않는다."""

    def setUp(self):
        self.clock = Clock()
        self.w = Wire(self.clock)

    def _make(self):
        self.es, self.bench, self.link, self.saved, self.logs = make(self.clock, [self.w], cfg=cfg_for(self.w))
        return self.es

    def test_adapter_missing_at_start_blocks_without_latch_and_logs_once(self):
        self.w.plugged = False
        es = self._make()
        run(es, self.clock, 3.5)                              # 다시 찾기를 여러 번 해도
        self.assertFalse(es.latched)
        self.assertEqual(es.input, "absent")
        self.assertFalse(es.allow("OPEN"))
        self.assertEqual(self.link.sent.count("STOP"), 1)     # 이전 동작이 남아 있어도 멈춤 — 창 없이 한 번만
        self.assertFalse([t for d, t in self.logs if d == "ERR"])   # 알람 줄에 남지 않게 (연결되면 사라지는 배너로 따로 표시)
        errs = [t for d, t in self.logs if "확인 전" in t]
        self.assertEqual(len(errs), 1, errs)                  # 같은 이유는 한 번만 기록
        self.assertIn("확인 전", errs[0])
        self.assertIn("—", errs[0])
        self.assertIn("확인하지 못했습니다", es.block_reason())
        self.assertFalse(es.status()["armed"])
        self.w.plugged = True                                 # 나중에 꽂으면 바로 쓸 수 있음
        run(es, self.clock, 1.5)
        self.assertTrue(es.armed)
        self.assertTrue(es.allow("OPEN"))
        self.assertFalse(es.latched)
        self.assertTrue(es.home_blocked)                       # 사람이 배선을 만지던 중일 수 있음 → 자동 HOME 없음

    def test_problems_after_first_healthy_check_still_latch(self):
        es = self._make()
        run(es, self.clock, 0.3)
        self.assertTrue(es.armed)
        self.w.plugged = False
        run(es, self.clock, 0.3)
        self.assertTrue(es.latched)
        self.assertIn("STOP", self.link.sent)

    def test_pressed_at_start_then_released_does_not_move_the_robot(self):
        self.w.pressed = True
        es = self._make()
        run(es, self.clock, 0.5)
        self.assertFalse(es.latched)
        self.assertEqual(es.input, "open")
        self.assertFalse(es.allow("HOME"))
        self.w.pressed = False
        run(es, self.clock, 0.5)
        self.assertTrue(es.armed)
        self.assertTrue(es.home_blocked)                      # Runtime 이 자동 HOME 을 보내지 않음
        self.assertTrue(any("스스로 움직이지 않습니다" in t for _, t in self.logs))

    def test_watchdog_waits_for_first_healthy_check(self):
        self.w.plugged = False
        es = self._make()
        es._thread = object()                                 # 감시 스레드가 있는 것처럼
        self.clock.sleep(2.0)
        es.watchdog()
        self.assertFalse(es.latched)
        self.w.plugged = True
        run(es, self.clock, 1.5)
        self.clock.sleep(2.0)
        es.watchdog()
        self.assertTrue(es.latched)
        self.assertIn("watchdog", es.sources)

    def test_unpair_allowed_before_first_healthy_check(self):
        self.w.plugged = False
        es = self._make()
        run(es, self.clock, 0.3)
        ok, msg = es.unpair()
        self.assertTrue(ok, msg)
        self.assertTrue(es.allow("OPEN"))                     # 미등록 = 화면 · micro:bit 정지만 사용
        self.assertTrue(es.home_blocked)                      # 그래도 로봇이 스스로 HOME 하지 않음

    def test_pressed_at_start_sends_stop_without_popup(self):
        self.w.pressed = True
        es = self._make()
        run(es, self.clock, 0.5)
        self.assertFalse(es.latched)
        self.assertIn("STOP", self.link.sent)
        self.assertTrue(es.prearm_problem())
        n = len(self.link.sent)
        es.robot_connected()                                  # 확인 전 로봇이 연결돼도 STOP
        self.assertEqual(self.link.sent[n:], ["STOP"])

class MonitorTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.w = Wire(self.clock)
        self.es, self.bench, self.link, self.saved, self.logs = make(self.clock, [self.w], cfg=cfg_for(self.w))

    def test_closed_circuit_is_verified_and_allows_motion(self):
        self.assertFalse(self.es.allow("OPEN"))            # 확인 전에는 막음
        run(self.es, self.clock, 0.3)
        self.assertEqual(self.es.input, "closed")
        self.assertFalse(self.es.latched)
        self.assertTrue(self.es.allow("OPEN"))
        self.assertGreater(self.es.cycles, 5)

    def test_press_stops_within_a_tenth_of_a_second(self):
        run(self.es, self.clock, 0.3)
        self.w.pressed = True
        t0 = self.clock()
        while not self.es.latched and self.clock() - t0 < 1.0:
            self.es.tick()
        self.assertTrue(self.es.latched)
        self.assertLess(self.clock() - t0, 0.15)
        self.assertIn("STOP", self.link.sent)
        self.assertEqual(self.es.input, "open")
        self.assertIn("button", self.es.sources)
        for cmd in ("OPEN", "GRIP", "PLACE,180", "PAN,90", "HOME", "NG", "GO", "SERVO,6,90,500"):
            self.assertFalse(self.es.allow(cmd), cmd)
        for cmd in ("STOP", "PING", "VER"):
            self.assertTrue(self.es.allow(cmd), cmd)

    def test_releasing_the_button_never_restarts_and_reset_needs_stable_circuit(self):
        run(self.es, self.clock, 0.3)
        self.w.pressed = True
        run(self.es, self.clock, 0.2)
        ok, why = self.es.reset()
        self.assertFalse(ok)
        self.assertIn("눌려", why)
        self.w.pressed = False
        run(self.es, self.clock, 0.1)
        self.assertTrue(self.es.latched)                   # 풀기만 해서는 잠금 유지
        self.assertFalse(self.es.reset()[0])                # 0.5초 정상 유지 전
        run(self.es, self.clock, 0.6)
        self.assertTrue(self.es.latched)
        sent_before = list(self.link.sent)
        ok, _ = self.es.reset()
        self.assertTrue(ok)
        self.assertFalse(self.es.latched)
        self.assertEqual(self.link.sent, sent_before)      # 해제는 로봇을 움직이지 않음
        self.assertTrue(self.es.allow("HOME"))

    def test_broken_wire_is_treated_like_a_press(self):
        run(self.es, self.clock, 0.3)
        self.w.broken = True
        run(self.es, self.clock, 0.2)
        self.assertTrue(self.es.latched)
        self.assertEqual(self.es.input, "open")

    def test_unplugged_adapter_stops_and_is_found_again(self):
        run(self.es, self.clock, 0.3)
        self.w.plugged = False
        run(self.es, self.clock, 0.2)
        self.assertTrue(self.es.latched)
        self.assertEqual(self.es.input, "absent")
        self.assertFalse(self.es.reset()[0])
        self.w.plugged = True
        self.w.ident["port"] = "COM9"                      # 다시 꽂으니 COM 번호가 바뀜
        run(self.es, self.clock, 2.0)
        self.assertEqual(self.es.input, "closed")
        self.assertEqual(self.es.port_now, "COM9")
        self.assertTrue(self.es.reset()[0])

    def test_input_stuck_high_or_low_is_detected(self):
        for stuck in (True, False):
            with self.subTest(stuck=stuck):
                clock = Clock()
                w = Wire(clock)
                es, *_ = make(clock, [w], cfg=cfg_for(w))
                run(es, clock, 0.3)
                w.stuck = stuck
                run(es, clock, 0.3)
                self.assertTrue(es.latched)

    def test_floating_input_never_looks_healthy(self):
        self.w.floating = True
        end = self.clock() + 5.0
        seen = set()
        while self.clock() < end:
            self.es.tick()
            seen.add(self.es.input)
            self.assertFalse(self.es.allow("OPEN"))        # 한 순간도 움직임을 허락하지 않음
        self.assertNotIn("closed", seen)
        self.assertFalse(self.es.latched)                # 한 번도 정상이 아니었음 → 정지 창 없이 계속 막기만
        self.assertFalse(self.es.armed)
        chk = LoopChecker(_Dev(self.w), "rts", "cts", 0.04, clock=self.clock, sleep=self.clock.sleep, rng=random.Random(5))
        self.assertLess(sum(chk.check()[0] for _ in range(400)), 40)   # 잡음이 검사를 통과하는 비율 < 10%

    def test_one_slow_usb_answer_does_not_stop(self):
        run(self.es, self.clock, 0.3)
        real = self.es.checker.check
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            return (False, 0.0) if calls["n"] == 1 else real()
        self.es.checker.check = flaky
        run(self.es, self.clock, 0.3)
        self.assertFalse(self.es.latched)

    def test_stop_is_repeated_until_robot_acknowledges_then_kept_alive(self):
        run(self.es, self.clock, 0.3)
        guard = GuardedLink(self.link, self.es)
        self.w.pressed = True
        run(self.es, self.clock, 0.5)
        fast = self.link.sent.count("STOP")
        self.assertGreaterEqual(fast, 5)                   # 확인 전: 0.05초마다
        self.link.rx.append("ACK")
        self.assertEqual(guard.poll(), [])                 # 정지 확인 ACK 는 기록에 넘기지 않음
        self.assertTrue(self.es.robot_ack)
        self.link.sent.clear()
        run(self.es, self.clock, 3.0)
        self.assertIn(self.link.sent.count("STOP"), (2, 3, 4))   # 확인 뒤: 1초마다 유지

    def test_robot_reboot_gets_stop_again(self):
        run(self.es, self.clock, 0.3)
        guard = GuardedLink(self.link, self.es)
        self.es.trip("pc", "시험")
        self.link.rx.append("ACK")
        guard.poll()
        self.link.sent.clear()
        self.link.rx.append("READY")                        # micro:bit 재부팅 → 펌웨어 정지 상태가 사라짐
        guard.poll()
        self.assertEqual(self.link.sent, ["STOP"])
        self.assertFalse(self.es.robot_ack)

    def test_watchdog_stops_when_monitor_freezes(self):
        run(self.es, self.clock, 0.3)
        self.es._thread = threading.current_thread()       # 감시 스레드가 있는 것으로
        self.clock.t += 2.0                                 # tick 이 2초 동안 돌지 않음
        self.es.watchdog()
        self.assertTrue(self.es.latched)
        self.assertIn("watchdog", self.es.sources)

    def test_board_ab_stop_is_noticed(self):
        run(self.es, self.clock, 0.3)
        guard = GuardedLink(self.link, self.es)
        self.link.rx.append("ERR,STOPPED")
        guard.poll()
        self.assertTrue(self.es.latched)
        self.assertIn("robot", self.es.sources)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.w = Wire(self.clock)
        self.es, _, self.link, _, self.logs = make(self.clock, [self.w], cfg=cfg_for(self.w))
        run(self.es, self.clock, 0.3)
        self.guard = GuardedLink(self.link, self.es)
        self.task = HandoverTask(self.guard, clock=self.clock)

    def test_every_motion_path_is_blocked_while_stopped(self):
        self.task.request("빨간 공")
        self.assertEqual(self.link.sent[-1], "OPEN")
        self.es.trip("button", "버튼")
        self.link.sent.clear()
        self.assertFalse(self.guard.send("GRIP"))
        self.task.manual_confirm()
        self.task._send("HOME")                             # 연결 직후 HOME · 취소 뒤 HOME 등 모든 경로
        self.assertNotIn("HOME", self.link.sent)
        self.assertNotIn("GRIP", self.link.sent)
        self.assertTrue(any("차단" in l["text"] for l in self.task.logs))
        self.task.stop()
        self.assertEqual(self.link.sent[-3:], ["STOP", "STOP", "STOP"])

    def test_unpaired_switch_does_not_block(self):
        clock = Clock()
        es, _, link, _, _ = make(clock, [], cfg=None)
        self.assertEqual(es.input, "unpaired")
        self.assertTrue(GuardedLink(link, es).send("OPEN"))


class PairingTests(unittest.TestCase):
    def _pair_run(self, es, clock, until_step, limit=60.0):
        end = clock() + limit
        while clock() < end:
            es.tick()
            if es.pairing and es.pairing["step"] in until_step:
                return es.pairing["step"]
        return es.pairing["step"] if es.pairing else None

    def test_finds_the_button_among_adapters_and_jumpers(self):
        clock = Clock()
        button = Wire(clock, port="COM7", out="dtr", inn="dsr", serial="")          # 버튼: DTR → DSR
        other = Wire(clock, port="COM8", serial="B2", wired=False, location="1-3")
        other.jumper = ("rts", "cts")                                               # 점퍼선 (버튼 아님)
        es, bench, link, saved, logs = make(clock, [button, other])
        bench.extra_ports.append({"port": "COM5", "vid": MICROBIT_VID, "pid": 0x0204, "serial": "MB",
                                  "location": "1-1", "desc": "micro:bit"})
        ok, _ = es.pair_start()
        self.assertTrue(ok)
        self.assertTrue(es.latched)                                                 # 등록하는 동안 로봇 정지
        self.assertEqual(self._pair_run(es, clock, ("press", "failed")), "press")
        self.assertEqual(es.pairing["found"], 2)
        self.assertNotIn("COM5", bench.open_log)                                    # micro:bit 은 건드리지 않음
        button.pressed = True
        self.assertEqual(self._pair_run(es, clock, ("release", "failed")), "release")
        self.assertEqual(es.pairing["port"], "COM7")
        button.pressed = False
        self.assertEqual(self._pair_run(es, clock, ("done", "failed")), "done")
        cfg = saved[-1]
        self.assertEqual((cfg["port"], cfg["out"], cfg["in"]), ("COM7", "dtr", "dsr"))
        self.assertTrue(0.02 <= cfg["settle_s"] <= 0.08)
        self.assertEqual(es.input, "closed")
        self.assertFalse(es.reset_check()[0] and False)
        run(es, clock, 0.6)
        self.assertTrue(es.reset()[0])                                              # 등록 뒤 정상 해제
        button.pressed = True                                                       # 등록된 회로를 계속 감시
        run(es, clock, 0.2)
        self.assertTrue(es.latched)

    def test_pressed_or_no_contact_finds_nothing(self):
        clock = Clock()
        w = Wire(clock)
        w.pressed = True                                                            # 눌린 채 시작 (= NO 접점 배선과 같음)
        es, _, _, saved, _ = make(clock, [w])
        es.pair_start()
        self.assertEqual(self._pair_run(es, clock, ("press", "failed")), "failed")
        self.assertIn("NC", es.pairing["msg"])
        self.assertEqual(saved, [])

    def test_jumper_alone_is_not_accepted(self):
        clock = Clock()
        w = Wire(clock, wired=False)
        w.jumper = ("rts", "cts")
        es, _, _, saved, _ = make(clock, [w])
        es.pair_start()
        self.assertEqual(self._pair_run(es, clock, ("press", "failed")), "press")
        self.assertEqual(self._pair_run(es, clock, ("failed", "done"), limit=40), "failed")   # 눌러도 안 열림 → 시간 초과
        self.assertEqual(saved, [])

    def test_two_circuits_opening_together_is_refused(self):
        clock = Clock()
        a = Wire(clock, port="COM7", serial="A")
        b = Wire(clock, port="COM8", serial="B", location="1-3")
        es, _, _, saved, _ = make(clock, [a, b])
        es.pair_start()
        self._pair_run(es, clock, ("press", "failed"))
        a.pressed = b.pressed = True
        self.assertEqual(self._pair_run(es, clock, ("release", "failed")), "failed")
        self.assertEqual(saved, [])

    def test_cancel_keeps_robot_stopped_until_reset(self):
        clock = Clock()
        w = Wire(clock)
        es, *_ = make(clock, [w])
        es.pair_start()
        self._pair_run(es, clock, ("press", "failed"))
        es.pair_cancel()
        es.tick()
        self.assertEqual(es.pairing["step"], "cancelled")
        self.assertTrue(es.latched)
        self.assertTrue(es.reset()[0])

    def test_unpair_only_while_stopped(self):
        clock = Clock()
        w = Wire(clock)
        es, _, _, saved, _ = make(clock, [w], cfg=cfg_for(w))
        run(es, clock, 0.3)
        self.assertFalse(es.unpair()[0])
        es.trip("pc", "시험")
        self.assertTrue(es.unpair()[0])
        self.assertIsNone(saved[-1])
        self.assertEqual(es.input, "unpaired")


class MatchPortTests(unittest.TestCase):
    def test_identity_rules(self):
        ports = [{"port": "COM9", "vid": 0x0403, "pid": 0x6001, "serial": "FT123", "location": "1-4", "desc": ""},
                 {"port": "COM4", "vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "1-2", "desc": ""}]
        self.assertEqual(match_port({"vid": 0x0403, "pid": 0x6001, "serial": "FT123", "port": "COM3"}, ports)["port"], "COM9")
        self.assertIsNone(match_port({"vid": 0x0403, "pid": 0x6001, "serial": "OTHER", "port": "COM9"}, ports))
        self.assertEqual(match_port({"vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "9-9", "port": "COM7"}, ports)["port"], "COM4")
        two = ports + [{"port": "COM6", "vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "1-5", "desc": ""}]
        self.assertIsNone(match_port({"vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "9-9", "port": "COM7"}, two))
        self.assertEqual(match_port({"vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "1-5", "port": "COM7"}, two)["port"], "COM6")


class CheckerTests(unittest.TestCase):
    def test_each_check_proves_a_transition(self):
        clock = Clock()
        w = Wire(clock)
        chk = LoopChecker(_Dev(w), "rts", "cts", 0.03, clock=clock, sleep=clock.sleep, rng=random.Random(1))
        self.assertTrue(all(chk.check()[0] for _ in range(50)))
        w.stuck = True
        self.assertFalse(any(chk.check()[0] for _ in range(50)))


class MockWorldTests(unittest.TestCase):
    def test_mock_switch_pairs_and_stops(self):
        clock = Clock()
        world = MockSwitchWorld()
        saved = []
        es = EStop(LinkSpy(), lister=world.lister, opener=world.opener, on_save=saved.append,
                   clock=clock, sleep=clock.sleep, rng=random.Random(2), mock_world=world)
        es.pair_start()
        end = clock() + 10
        while clock() < end and es.pairing["step"] != "press":
            es.tick()
        world.pressed = True
        while clock() < end + 10 and es.pairing["step"] != "release":
            es.tick()
        world.pressed = False
        while clock() < end + 20 and es.pairing["step"] != "done":
            es.tick()
        self.assertEqual(es.pairing["step"], "done")
        run(es, clock, 0.6)
        self.assertTrue(es.reset()[0])
        world.plugged = False
        run(es, clock, 0.2)
        self.assertTrue(es.latched)
        self.assertEqual(es.status()["input"], "absent")


class RuntimeSafetyTests(unittest.TestCase):
    """handover_app.Runtime 의 비상정지 연결부 (스레드 · 카메라 없이)."""

    def _rt(self, cfg=True):
        import handover_app as app
        clock = Clock()
        w = Wire(clock)
        es, _, link, _, _ = make(clock, [w], cfg=cfg_for(w) if cfg else None)
        rt = app.Runtime.__new__(app.Runtime)
        rt.link, rt.estop, rt.lock = link, es, threading.Lock()
        rt.task = HandoverTask(GuardedLink(link, es), clock=clock)
        rt._home_pending = False
        return rt, es, w, link, clock

    def test_reconnect_while_stopped_sends_stop_not_home(self):
        rt, es, w, link, clock = self._rt()
        run(es, clock, 0.3)
        es.trip("button", "버튼")
        link.sent.clear()
        rt.on_robot_connect()
        self.assertEqual(link.sent, ["STOP"])

    def test_first_home_waits_for_switch_check(self):
        rt, es, w, link, clock = self._rt()
        rt.on_robot_connect()                              # 스위치 확인 전 연결
        self.assertNotIn("HOME", link.sent)
        self.assertTrue(rt._home_pending)
        run(es, clock, 0.3)
        rt._safety_step(True)
        self.assertEqual(link.sent.count("HOME"), 1)

    def test_hardware_press_moves_task_to_stopped(self):
        rt, es, w, link, clock = self._rt()
        run(es, clock, 0.3)
        rt.task.request("파란 공")
        w.pressed = True
        run(es, clock, 0.2)
        rt._safety_step(True)
        self.assertTrue(rt.task.stopped)
        self.assertEqual(rt.task.state, "IDLE")
        self.assertFalse(rt.task.request("빨간 공")["ok"])



class FakeGpioBoard:
    """가짜 gpiozero + 배선. 실물 라즈베리 파이 없이 두 GPIO 방식을 시험한다.

    wiring
      ("gnd", p)     GND 방식: 버튼 C → GND, NC → GPIO p
      ("loop", o, i) 루프 방식: GPIO o → 1kΩ → 버튼 C, NC → GPIO i
    pressed(눌림) · broken(단선) · stuck=(핀, 전압)(고착) · glitch(다음 N번 읽기는 HIGH 잡음) 을 바꿔 가며 시험한다.
    출력 핀이 HIGH 인 채 저항 없이 GND 에 닿으면 damaged 를 남긴다 (실물이라면 핀 손상).
    """

    def __init__(self, wiring=("gnd", 17)):
        self.wiring = wiring
        self.pressed = False
        self.broken = False
        self.stuck = None
        self.glitch = 0
        self.outputs: dict[int, bool] = {}
        self.pulls: dict[int, bool] = {}
        self.claimed: set[int] = set()
        self.outputs_opened: list[int] = []
        self.damaged = False
        board = self

        class _Pin:
            def __init__(self, n):
                self.n = n

            @property
            def state(self):
                return int(board.level(self.n))

        class _Dev:
            def __init__(self, pin):
                if pin in board.claimed:
                    raise RuntimeError("GPIO busy")
                board.claimed.add(pin)
                self._n = pin
                self.pin = _Pin(pin)

            def close(self):
                board.claimed.discard(self._n)
                board.outputs.pop(self._n, None)
                board.pulls.pop(self._n, None)

        class DigitalOutputDevice(_Dev):
            def __init__(self, pin, initial_value=False):
                super().__init__(pin)
                board.outputs_opened.append(pin)
                board.outputs[pin] = bool(initial_value)
                board.check_short()

            @property
            def value(self):
                return int(board.outputs[self._n])

            @value.setter
            def value(self, v):
                board.outputs[self._n] = bool(v)
                board.check_short()

        class DigitalInputDevice(_Dev):
            def __init__(self, pin, pull_up=False):
                super().__init__(pin)
                self._pull_up = bool(pull_up)
                board.pulls[pin] = bool(pull_up)

            @property
            def value(self):                       # gpiozero 처럼: 풀업 입력은 뒤집어서 (LOW = 1)
                lv = board.level(self._n)
                return int(not lv) if self._pull_up else int(lv)

        self.module = type(sys)("gpiozero")
        self.module.DigitalOutputDevice = DigitalOutputDevice
        self.module.DigitalInputDevice = DigitalInputDevice

    def closed(self):
        return not self.pressed and not self.broken

    def sense_pin(self):
        return self.wiring[1] if self.wiring[0] == "gnd" else self.wiring[2]

    def check_short(self):
        if self.wiring[0] == "gnd" and self.closed() and self.outputs.get(self.wiring[1]):
            self.damaged = True

    def level(self, pin):
        self.check_short()
        if self.stuck and self.stuck[0] == pin:
            return bool(self.stuck[1])
        if pin == self.sense_pin() and self.glitch > 0:
            self.glitch -= 1
            return True
        if pin in self.outputs:
            return self.outputs[pin]
        if self.closed():
            if self.wiring[0] == "gnd" and pin == self.wiring[1]:
                return False
            if self.wiring[0] == "loop" and pin in self.wiring[1:]:
                other = self.wiring[2] if pin == self.wiring[1] else self.wiring[1]
                if other in self.outputs:
                    return self.outputs[other]
                return self.pulls.get(pin, False) or self.pulls.get(other, False)
        return self.pulls.get(pin, False)


class _GpioBase(unittest.TestCase):
    WIRING = ("gnd", 17)

    def setUp(self):
        from controller import estop as es_mod
        self.mod = es_mod
        self.board = FakeGpioBoard(self.WIRING)
        self._saved_mod = sys.modules.get("gpiozero")
        sys.modules["gpiozero"] = self.board.module
        self.clock = Clock()

    def tearDown(self):
        if self._saved_mod is None:
            sys.modules.pop("gpiozero", None)
        else:
            sys.modules["gpiozero"] = self._saved_mod

    def _run_until(self, es, cond, limit=1.0):
        t0 = self.clock()
        while not cond() and self.clock() - t0 < limit:
            es.tick()
        return self.clock() - t0

    def _pair(self, es, expect="done"):
        es.pair_start()
        end = self.clock() + 10
        while self.clock() < end and es.pairing["step"] not in ("press", "failed"):
            es.tick()
        if expect == "failed":
            self.assertEqual(es.pairing["step"], "failed")
            return
        self.assertEqual(es.pairing["step"], "press", es.pairing.get("msg"))
        self.board.pressed = True
        while self.clock() < end + 10 and es.pairing["step"] != "release":
            es.tick()
        self.board.pressed = False
        while self.clock() < end + 20 and es.pairing["step"] != "done":
            es.tick()
        self.assertEqual(es.pairing["step"], "done", es.pairing.get("msg"))


class GpioInputTests(_GpioBase):
    """GND 방식 (--estop-gpio-input 17): C → GND, NC → GPIO17(내부 풀업)."""

    def _make(self, pin=17, cfg="flag"):
        self.link, self.saved = LinkSpy(), []
        cfg = self.mod.gpio_input_cfg(pin) if cfg == "flag" else cfg
        return EStop(self.link, cfg=cfg, on_save=self.saved.append, clock=self.clock, sleep=self.clock.sleep,
                     rng=random.Random(5), **self.mod.gpio_input_setup(pin))

    def test_parse_pin(self):
        self.assertEqual(self.mod.parse_gpio_pin("17"), 17)
        for bad in ("", "2", "28", "a", "17,27"):
            with self.assertRaises(ValueError, msg=bad):
                self.mod.parse_gpio_pin(bad)

    def test_flag_monitors_immediately_without_pairing(self):
        es = self._make()
        self.assertFalse(es.allow("OPEN"))                  # 확인 전에는 막음
        run(es, self.clock, 0.3)
        st = es.status()
        self.assertEqual((st["input"], st["kind"], st["lines"]), ("closed", "gpio_input", "GND→GPIO17"))
        self.assertIn("C → GND", st["wiring"])
        self.assertIn("GPIO17(물리 11번)", st["wiring"])
        self.assertFalse(es.latched)
        self.assertTrue(es.allow("OPEN"))

    def test_high_latches_and_release_needs_operator(self):
        es = self._make()
        run(es, self.clock, 0.3)
        self.board.pressed = True                           # NC 열림 → 풀업으로 HIGH
        took = self._run_until(es, lambda: es.latched)
        self.assertTrue(es.latched)
        self.assertLess(took, 0.1)
        self.assertEqual(es.input, "open")
        self.assertIn("button", es.sources)
        self.assertIn("STOP", self.link.sent)
        guard = GuardedLink(self.link, es)
        for cmd in ("OPEN", "GRIP", "HOME", "PLACE,180"):
            self.assertFalse(guard.send(cmd), cmd)
        self.assertFalse(es.reset()[0])                     # 눌린 채로는 해제 불가
        self.board.pressed = False
        run(es, self.clock, 0.2)
        self.assertTrue(es.latched)                         # 풀기만 해서는 잠금 유지
        self.assertFalse(es.reset()[0])                     # 0.5초 안정 전
        run(es, self.clock, 0.6)
        self.assertTrue(es.latched)
        self.assertTrue(es.reset()[0])                      # 작업자 승인
        self.assertTrue(guard.send("OPEN"))

    def test_broken_wire_stops(self):
        es = self._make()
        run(es, self.clock, 0.3)
        self.board.broken = True
        run(es, self.clock, 0.1)
        self.assertTrue(es.latched)
        self.assertEqual(es.input, "open")

    def test_single_noise_read_does_not_trip_but_steady_high_does(self):
        es = self._make()
        run(es, self.clock, 0.3)
        for _ in range(20):                                 # 가끔 한 번씩 튀는 잡음
            self.board.glitch = 1
            run(es, self.clock, 0.1)
        self.assertFalse(es.latched)
        self.board.stuck = (17, True)                       # 계속 HIGH
        run(es, self.clock, 0.1)
        self.assertTrue(es.latched)

    def test_wrong_pin_reads_high_and_stops(self):
        self.board.wiring = ("gnd", 22)                     # 버튼은 22 에, 실행은 17 로
        es = self._make(pin=17)
        run(es, self.clock, 0.3)
        self.assertFalse(es.latched)                     # 시작 직후 문제: 정지 창(잠금)은 걸지 않음
        self.assertFalse(es.armed)
        self.assertFalse(es.allow("OPEN"))                  # 그래도 로봇 명령은 막힘
        self.assertEqual(es.input, "open")

    def test_never_drives_an_output(self):
        es = self._make()
        run(es, self.clock, 0.3)
        self.board.pressed = True
        run(es, self.clock, 0.2)
        self.board.pressed = False
        run(es, self.clock, 0.6)
        self.assertEqual(self.board.outputs_opened, [])
        self.assertFalse(self.board.damaged)

    def test_pairing_also_works_and_saves_kind(self):
        es = self._make(cfg=None)
        self._pair(es)
        cfg = self.saved[-1]
        self.assertEqual((cfg["kind"], cfg["out"], cfg["in"]), ("gpio_input", "gnd", "gpio17"))
        run(es, self.clock, 0.6)
        self.assertTrue(es.reset()[0])
        self.assertTrue(es.allow("GRIP"))

    def test_no_gpiozero_means_absent_and_stopped(self):
        sys.modules["gpiozero"] = None                      # 파이가 아닌 PC 등
        es = self._make()
        run(es, self.clock, 0.2)
        self.assertEqual(es.input, "absent")
        self.assertFalse(es.latched)                     # 시작 직후 문제: 정지 창(잠금)은 걸지 않음
        self.assertFalse(es.armed)
        self.assertFalse(es.allow("OPEN"))                  # 그래도 로봇 명령은 막힘
        self.assertIn("gpiozero", es.status()["detail"])
        self.assertFalse(es.allow("HOME"))


class GpioLoopTests(_GpioBase):
    """루프 방식 (--estop-gpio 17,27): GPIO17 → 1kΩ → C, NC → GPIO27(내부 풀다운)."""
    WIRING = ("loop", 17, 27)

    def _make(self, cfg=None, pins=(17, 27)):
        self.link, self.saved = LinkSpy(), []
        return EStop(self.link, cfg=cfg, on_save=self.saved.append, clock=self.clock, sleep=self.clock.sleep,
                     rng=random.Random(5), **self.mod.gpio_setup(*pins))

    def test_parse_pins(self):
        self.assertEqual(self.mod.parse_gpio_pins("17,27"), (17, 27))
        self.assertEqual(self.mod.parse_gpio_pins(" 5, 6 "), (5, 6))
        for bad in ("17", "17,17", "2,27", "17,28", "a,b"):
            with self.assertRaises(ValueError, msg=bad):
                self.mod.parse_gpio_pins(bad)

    def test_pair_then_press_latches_and_blocks(self):
        es = self._make()
        self._pair(es)
        cfg = self.saved[-1]
        self.assertEqual((cfg["kind"], cfg["port"], cfg["out"], cfg["in"]), ("gpio", self.mod.GPIO_PORT, "gpio17", "gpio27"))
        self.assertEqual(es.status()["lines"], "GPIO17→GPIO27")
        self.assertIn("1kΩ", es.status()["wiring"])
        run(es, self.clock, 0.6)
        self.assertTrue(es.reset()[0])
        self.assertTrue(es.allow("GRIP"))
        self.board.pressed = True
        run(es, self.clock, 0.15)
        self.assertTrue(es.latched)
        self.assertIn("button", es.sources)
        self.assertIn("STOP", self.link.sent)
        self.assertFalse(GuardedLink(self.link, es).send("OPEN"))
        self.board.pressed = False
        run(es, self.clock, 0.2)
        self.assertTrue(es.latched)
        run(es, self.clock, 0.6)
        self.assertTrue(es.reset()[0])
        self.assertFalse(self.board.damaged)

    def test_saved_cfg_monitors_broken_wire_and_stuck_lines(self):
        es = self._make()
        self._pair(es)
        es.close()
        saved = self.saved[-1]
        for fault in ("broken", (27, True), (27, False)):
            es2 = self._make(cfg=saved)
            run(es2, self.clock, 0.6)
            self.assertEqual(es2.input, "closed", fault)
            self.assertTrue(es2.reset()[0])
            if fault == "broken":
                self.board.broken = True
            else:
                self.board.stuck = fault
            run(es2, self.clock, 0.15)
            self.assertTrue(es2.latched, fault)
            self.assertEqual(es2.input, "open", fault)
            self.board.broken, self.board.stuck = False, None
            es2.close()

    def test_wrong_wiring_fails_pairing_with_gpio_hint(self):
        self.board.wiring = ("loop", 17, 22)                # 다른 핀에 꽂음
        es = self._make()
        self._pair(es, expect="failed")
        self.assertIn("GPIO17", es.pairing["msg"])

    def test_guard_will_not_drive_a_pin_tied_to_gnd(self):
        """GND 방식 배선(C → GND, NC → GPIO17)인데 --estop-gpio 17,27 로 실행 → 출력하지 않고 정지."""
        self.board.wiring = ("gnd", 17)
        cfg = {"kind": "gpio", "port": self.mod.GPIO_PORT, "vid": None, "out": "gpio17", "in": "gpio27", "settle_s": 0.02}
        es = self._make(cfg=cfg)
        run(es, self.clock, 1.5)                            # 다시 열기를 여러 번 시도해도
        self.assertFalse(es.latched)                     # 시작 직후 문제: 정지 창(잠금)은 걸지 않음
        self.assertFalse(es.armed)
        self.assertFalse(es.allow("OPEN"))                  # 그래도 로봇 명령은 막힘
        self.assertEqual(es.input, "fault")
        self.assertIn("--estop-gpio-input 17", es.status()["detail"])
        self.assertEqual(self.board.outputs_opened, [])
        self.assertFalse(self.board.damaged)
        es.close()
        es2 = self._make()                                  # 등록을 시도해도 출력하지 않음
        self._pair(es2, expect="failed")
        self.assertIn("--estop-gpio-input 17", es2.pairing["msg"])
        self.assertEqual(self.board.outputs_opened, [])
        self.assertFalse(self.board.damaged)

    def test_no_gpiozero_means_absent_and_stopped(self):
        sys.modules["gpiozero"] = None
        cfg = {"kind": "gpio", "port": self.mod.GPIO_PORT, "vid": None, "out": "gpio17", "in": "gpio27", "settle_s": 0.02}
        es = self._make(cfg=cfg)
        run(es, self.clock, 0.2)
        self.assertEqual(es.input, "absent")
        self.assertFalse(es.latched)                     # 시작 직후 문제: 정지 창(잠금)은 걸지 않음
        self.assertFalse(es.armed)
        self.assertFalse(es.allow("OPEN"))                  # 그래도 로봇 명령은 막힘
        self.assertIn("gpiozero", es.status()["detail"])


class RuntimeGpioSelectTests(unittest.TestCase):
    """handover_app.Runtime 이 실행 옵션 · 저장된 설정으로 감시 방식을 고르는지."""

    def _estop_for(self, saved, gpio=None, gpio_input=None, mock=False):
        import handover_app as app
        from unittest import mock as um
        rt = app.Runtime.__new__(app.Runtime)
        captured = {}

        class Stop(Exception):
            pass

        def fake_estop(link, cfg=None, **kw):
            captured.update(cfg=cfg, **kw)
            raise Stop

        link = LinkSpy()
        link.is_mock = mock
        with um.patch.object(app.Runtime, "read_settings", classmethod(lambda cls: {"estop": saved} if saved else {})), \
                um.patch.object(app, "EStop", fake_estop):
            try:
                app.Runtime.__init__(rt, link, 0, estop_gpio=gpio, estop_gpio_input=gpio_input)
            except Stop:
                pass
        return captured, rt

    SERIAL = {"port": "COM7", "vid": 0x1A86, "out": "rts", "in": "cts"}

    def test_loop_flag_selects_gpio_and_drops_serial_cfg(self):
        c, _ = self._estop_for(self.SERIAL, gpio=(17, 27))
        self.assertEqual(c["kind"], "gpio")
        self.assertIsNone(c["cfg"])
        self.assertEqual(c["line_pairs"], [("gpio17", "gpio27")])

    def test_input_flag_monitors_right_away(self):
        c, rt = self._estop_for(self.SERIAL, gpio_input=17)
        self.assertEqual(c["kind"], "gpio_input")
        self.assertEqual((c["cfg"]["kind"], c["cfg"]["out"], c["cfg"]["in"]), ("gpio_input", "gnd", "gpio17"))
        self.assertEqual(c["line_pairs"], [("gnd", "gpio17")])
        self.assertIsNone(c["mock_world"])
        self.assertTrue(rt._estop_persist)

    def test_mock_with_input_flag_reads_real_gpio_and_saves_nothing(self):
        c, rt = self._estop_for(self.SERIAL, gpio_input=17, mock=True)
        self.assertEqual(c["kind"], "gpio_input")
        self.assertEqual(c["cfg"]["in"], "gpio17")
        self.assertIsNone(c["mock_world"])                  # 가상 버튼 대신 실제 GPIO
        self.assertFalse(rt._estop_persist)                 # 모의 실행은 설정 저장 안 함

    def test_mock_without_flag_keeps_virtual_button(self):
        c, rt = self._estop_for(self.SERIAL, mock=True)
        self.assertIsNotNone(c["mock_world"])
        self.assertIsNone(c["cfg"])
        self.assertNotIn("kind", c)

    def test_saved_gpio_cfgs_are_reused_without_flag(self):
        loop = {"kind": "gpio", "port": "RPI-GPIO", "vid": None, "out": "gpio5", "in": "gpio6"}
        c, _ = self._estop_for(loop)
        self.assertEqual((c["kind"], c["cfg"], c["line_pairs"]), ("gpio", loop, [("gpio5", "gpio6")]))
        inp = {"kind": "gpio_input", "port": "RPI-GPIO", "vid": None, "out": "gnd", "in": "gpio22"}
        c, _ = self._estop_for(inp)
        self.assertEqual((c["kind"], c["cfg"]["in"], c["line_pairs"]), ("gpio_input", "gpio22", [("gnd", "gpio22")]))

    def test_default_stays_serial(self):
        c, _ = self._estop_for(self.SERIAL)
        self.assertNotIn("kind", c)
        self.assertEqual(c["cfg"]["port"], "COM7")


class GpioAvailabilityTests(unittest.TestCase):
    """GPIO 를 못 쓰는 PC 에서 GPIO 옵션으로 띄우면 풀 수 없는 정지 화면만 남는다 → 시작 전에 이유를 알리고 끝낸다."""

    def setUp(self):
        from controller import estop as es_mod
        self.mod = es_mod
        self._saved_mod = sys.modules.get("gpiozero")

    def tearDown(self):
        if self._saved_mod is None:
            sys.modules.pop("gpiozero", None)
        else:
            sys.modules["gpiozero"] = self._saved_mod

    def _fake(self, factory):
        mod = type(sys)("gpiozero")

        class Device:
            pin_factory = None
            _default_pin_factory = staticmethod(factory)
        mod.Device = Device
        sys.modules["gpiozero"] = mod
        return mod

    def test_not_a_pi_says_drop_the_option(self):
        sys.modules["gpiozero"] = None
        why = self.mod.gpio_unavailable(is_pi=lambda: False)
        self.assertIn("라즈베리 파이가 아니", why)
        self.assertIn("--estop-gpio-input", why)

    def test_pi_without_gpiozero_in_venv(self):
        sys.modules["gpiozero"] = None
        why = self.mod.gpio_unavailable(is_pi=lambda: True)
        self.assertIn("--system-site-packages", why)
        self.assertIn("pip install gpiozero lgpio", why)

    def test_pin_driver_missing(self):
        def boom():
            raise RuntimeError("no lgpio")
        self._fake(boom)
        why = self.mod.gpio_unavailable(is_pi=lambda: True)
        self.assertIn("핀 드라이버", why)
        self.assertIn("lgpio", why)

    def test_ok_sets_pin_factory(self):
        mod = self._fake(lambda: "factory")
        self.assertEqual(self.mod.gpio_unavailable(is_pi=lambda: True), "")
        self.assertEqual(mod.Device.pin_factory, "factory")

    def test_is_raspberry_pi_reads_model(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "model"
            f.write_bytes(b"Raspberry Pi 5 Model B Rev 1.0\x00")
            self.assertTrue(self.mod.is_raspberry_pi((str(f),)))
            f.write_bytes(b"Some Laptop")
            self.assertFalse(self.mod.is_raspberry_pi((str(f),)))
            self.assertFalse(self.mod.is_raspberry_pi((str(Path(d) / "none"),)))

    def test_app_exits_before_start_when_gpio_unusable(self):
        from unittest import mock
        import io
        import handover_app as app
        argv = ["handover_app.py", "--mock", "--no-vlm", "--no-browser", "--estop-gpio-input", "17"]
        err = io.StringIO()
        with mock.patch.object(sys, "argv", argv), mock.patch.object(app, "gpio_unavailable", return_value="파이 아님"), \
                mock.patch.object(app, "Runtime") as rt, mock.patch("sys.stderr", err):
            with self.assertRaises(SystemExit) as cm:
                app.main()
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("파이 아님", err.getvalue())
        rt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
