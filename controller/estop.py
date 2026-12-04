"""비상정지(E-STOP) — 물리 버튼 감시 · 정지 잠금 · 로봇 명령 차단 · 스위치 등록.

3중 구조
  1) 하드웨어 (프로그램과 무관, 권장): 버튼의 NC 접점 ① 을 서보 전원(+) 선에 직렬로 넣는다.
     누르면 서보 전원이 바로 끊긴다. PC · micro:bit 가 멈춰 있어도 동작한다.
  2) 감지 (이 모듈): 버튼의 NC 접점 ② 를 USB-시리얼 어댑터(CH340 · CP2102 · FT232 등)의
     출력선(RTS 또는 DTR)과 입력선(CTS · DSR · DCD · RI) 사이에 연결한다.
     프로그램이 출력선을 무작위로 켰다 껐다 하고, 입력선이 그대로 따라오는지 1초에 수십 번 확인한다(능동 검사).
       따라옴      = 회로가 살아 있고 버튼이 풀려 있음
       안 따라옴   = 버튼 눌림 · 전선 끊김 · 접점 고장 · 선이 한쪽 값에 붙음  → 정지
       어댑터 없음 = 분리 · 고장                                            → 정지
     정상일 때 닫혀 있는 NC 접점을 쓰므로, 배선이 끊겨도 '눌림'과 똑같이 정지한다(fail-safe).
     라즈베리 파이에서 실행할 때는 어댑터 대신 GPIO 를 쓸 수 있다. 두 배선 중 하나만 쓴다 (섞으면 핀이 망가질 수 있음):
       GND 방식  (--estop-gpio-input 17): 버튼 C → GND(물리 6번), NC → GPIO17(물리 11번, 내부 풀업), NO 는 비움.
         LOW = 풀림, HIGH = 눌림 · 단선 → 정지. 핀 하나를 읽기만 한다 (InputChecker).
         신호선이 GND 에 닿는 고장(늘 LOW)은 '풀림'과 구별하지 못한다.
       루프 방식 (--estop-gpio 17,27): GPIO17(물리 11번) → 1kΩ → 버튼 C, NC → GPIO27(물리 13번, 내부 풀다운).
         어댑터와 같은 능동 검사라 신호선 고착까지 잡는다. 출력하기 전에 GPIO17 이 GND 에 묶여 있으면
         (GND 방식 배선) 출력하지 않고 '회로 이상'으로 정지한다.
       어느 쪽이든 GPIO 는 소프트웨어 정지 신호다. 서보 전원 차단은 별도로 구성하고,
       GPIO 에 쓰는 접점을 서보 전원(7.4V)과 함께 쓰지 않는다 (7.4V 가 GPIO 에 들어가면 파이가 망가짐).
  3) 소프트웨어 잠금: 정지가 걸리면
       - 로봇에 STOP 을 확인 응답(ACK)이 올 때까지 반복해서 보낸다 (펌웨어는 이동 중 USB 를 잠깐씩만 본다)
       - 잠금이 풀릴 때까지 STOP · PING · VER 외의 모든 로봇 명령을 한 곳(GuardedLink)에서 막는다
       - micro:bit 이 재부팅되거나 다시 연결되면 STOP 을 다시 보낸다 (펌웨어의 정지 상태는 재부팅하면 사라짐)
     해제 조건: 버튼이 풀리고 회로가 0.5초 동안 계속 정상 + 작업자가 화면에서 해제를 누름.
     버튼을 풀기만 해서는 로봇이 절대 움직이지 않는다.

스위치 등록(pair): 어느 어댑터의 어느 선이 비상정지 스위치인지 프로그램이 직접 찾는다.
  ① 찾기   — 버튼이 풀린 상태에서 모든 어댑터 · 선 조합을 검사해 신호가 되돌아오는 회로를 찾는다
  ② 누르기 — 작업자가 버튼을 누르면 그 회로가 열리는지 확인한다 (점퍼선 · 다른 장치와 구별)
  ③ 풀기   — 버튼을 돌려 풀면 다시 닫히는지 확인하고, 응답 시간을 재서 검사 간격을 맞춘다
  어댑터의 USB 정보(제조사 · 일련번호 · 꽂은 위치)와 선 조합을 저장하고, 다음 실행부터 자동으로 찾는다.
"""
from __future__ import annotations

import random
import sys
import threading
import time
from typing import Callable

OUT_LINES = ("rts", "dtr")
IN_LINES = ("cts", "dsr", "cd", "ri")
LINE_PAIRS = [(o, i) for o in OUT_LINES for i in IN_LINES]
LINE_KO = {"rts": "RTS", "dtr": "DTR", "cts": "CTS", "dsr": "DSR", "cd": "DCD", "ri": "RI"}
GPIO_PORT = "RPI-GPIO"     # GPIO 방식의 '포트' 이름 (설정 저장 · 화면 표시용)


# BCM 번호 → 40핀 헤더의 물리 번호
BCM_PHYS = {2: 3, 3: 5, 4: 7, 17: 11, 27: 13, 22: 15, 10: 19, 9: 21, 11: 23, 0: 27, 5: 29, 6: 31, 13: 33, 19: 35,
            26: 37, 14: 8, 15: 10, 18: 12, 23: 16, 24: 18, 25: 22, 8: 24, 7: 26, 1: 28, 12: 32, 16: 36, 20: 38, 21: 40}


def line_ko(line: str) -> str:
    """선 이름을 화면용으로: rts → RTS, gpio17 → GPIO17, gnd → GND."""
    return LINE_KO.get(line) or line.upper()


def gpio_pin(line: str) -> int:
    """'gpio17' → 17."""
    if not line.startswith("gpio"):
        raise ValueError(f"GPIO 선 이름이 아닙니다: {line}")
    return int(line[4:])


def pin_label(line: str) -> str:
    """'gpio17' → 'GPIO17(물리 11번)'."""
    if line.startswith("gpio"):
        n = gpio_pin(line)
        return f"GPIO{n}(물리 {BCM_PHYS[n]}번)" if n in BCM_PHYS else f"GPIO{n}"
    return line_ko(line)


ALLOWED_WHILE_STOPPED = ("STOP", "PING", "VER")
MICROBIT_VID = 0x0D28
INPUT_KO = {"unpaired": "미등록", "absent": "연결 안 됨", "closed": "정상", "open": "눌림", "fault": "회로 이상",
            "pairing": "등록 중", "checking": "확인 중"}


# ---------------------------------------------------------------- 장치
class SerialLoopDevice:
    """USB-시리얼 어댑터의 모뎀 제어선만 쓴다 (데이터는 주고받지 않음)."""

    def __init__(self, port: str):
        import serial
        self.port = port
        self.ser = serial.Serial(port, 9600, timeout=0, write_timeout=0)

    def set_out(self, line: str, value: bool) -> None:
        setattr(self.ser, line, bool(value))

    def read_in(self, line: str) -> bool:
        return bool(getattr(self.ser, line))

    def close(self) -> None:
        try:
            self.ser.close()
        except Exception:
            pass


PI_MODEL_FILES = ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model")


def is_raspberry_pi(model_files=PI_MODEL_FILES) -> bool:
    for f in model_files:
        try:
            with open(f, "rb") as fh:
                if b"Raspberry Pi" in fh.read():
                    return True
        except OSError:
            pass
    return False


def gpio_unavailable(is_pi: Callable[[], bool] = is_raspberry_pi) -> str:
    """GPIO 비상정지를 쓸 수 없으면 그 이유와 고치는 법(화면 · 터미널용), 쓸 수 있으면 ''.

    핀 드라이버(파이 5 는 lgpio)까지 열어 본다 — gpiozero 는 있어도 드라이버가 없으면 핀을 열 때 실패하기 때문.
    """
    try:
        import gpiozero
    except ImportError:
        if not is_pi():
            return ("이 컴퓨터는 라즈베리 파이가 아니어서(gpiozero 없음) GPIO 비상정지를 쓸 수 없습니다 — "
                    "--estop-gpio-input / --estop-gpio 옵션을 빼고 실행하십시오")
        return ("gpiozero 를 찾을 수 없습니다 — 가상환경(.venv)이 파이 OS 에 깔린 gpiozero 를 못 보는 경우입니다. "
                "python3 -m venv --system-site-packages .venv 로 가상환경을 다시 만들거나 "
                ".venv/bin/pip install gpiozero lgpio 를 실행하십시오")
    try:
        dev = gpiozero.Device
        if getattr(dev, "pin_factory", None) is None:
            dev.pin_factory = dev._default_pin_factory()
    except Exception as exc:
        return (f"GPIO 핀 드라이버를 열 수 없습니다 ({exc.__class__.__name__}) — 파이 5 는 lgpio 가 필요합니다. "
                ".venv/bin/pip install lgpio 를 실행하거나 python3 -m venv --system-site-packages .venv 로 가상환경을 다시 만드십시오")
    return ""


class GpioWiringError(RuntimeError):
    """GPIO 배선이 고른 방식과 맞지 않음 — 그대로 출력하면 핀이 망가질 수 있어 열지 않는다."""


class GpioLoopDevice:
    """루프 방식: 출력 핀 → 1kΩ → 버튼 C, NC → 입력 핀(내부 풀다운).

    선 이름은 'gpio17' 처럼 BCM 번호를 담는다. 핀은 처음 쓸 때 연다.
    gpiozero(라즈베리 파이 OS 기본 설치, 파이 5 는 lgpio 사용)가 없거나 파이가 아니면 열 때 예외 → '연결 안 됨'으로 정지.
    핀을 알려 주면(out_pin) 출력하기 전에 보호 검사를 한다 (_guard).
    """
    GUARD_READS = 5
    pin = staticmethod(gpio_pin)

    def __init__(self, port: str = GPIO_PORT, out_pin: int | None = None, in_pin: int | None = None):
        import gpiozero
        self._gz = gpiozero
        self.port = port
        self._outs: dict[str, object] = {}
        self._ins: dict[str, object] = {}
        if out_pin is not None:
            self._guard(out_pin, in_pin)

    def _guard(self, out_pin: int, in_pin: int | None) -> None:
        """출력 핀이 GND 에 묶여 있으면(GND 방식 배선: C → GND, NC → 이 핀) 출력하지 않는다.

        두 핀을 잠깐 내부 풀업 입력으로 열어 읽는다. 루프 배선이면 둘 다 HIGH, 출력 핀이 버튼을 거쳐 GND 에 닿아 있으면 LOW.
        버튼이 눌린 채 시작하면 이 검사로는 알 수 없다 — 그래서 루프 배선에는 1kΩ 을 반드시 넣는다.
        """
        probes = []
        try:
            for pin in (out_pin, in_pin):
                if pin is not None:
                    probes.append(self._gz.DigitalInputDevice(pin, pull_up=True))
            time.sleep(0.001)
            lows = sum(1 for _ in range(self.GUARD_READS) if not probes[0].pin.state)
        finally:
            for dev in probes:
                try:
                    dev.close()
                except Exception:
                    pass
        if lows * 2 > self.GUARD_READS:
            raise GpioWiringError(
                f"{pin_label(f'gpio{out_pin}')} 이 GND 에 연결돼 있습니다 — GND 방식 배선(C → GND, NC → GPIO{out_pin})으로 보입니다. "
                f"출력하면 핀이 망가질 수 있어 멈췄습니다. --estop-gpio-input {out_pin} 으로 실행하십시오")

    def set_out(self, line: str, value: bool) -> None:
        dev = self._outs.get(line)
        if dev is None:
            dev = self._outs[line] = self._gz.DigitalOutputDevice(self.pin(line), initial_value=False)
        dev.value = bool(value)

    def read_in(self, line: str) -> bool:
        dev = self._ins.get(line)
        if dev is None:
            dev = self._ins[line] = self._gz.DigitalInputDevice(self.pin(line), pull_up=False)
        return bool(dev.value)

    def close(self) -> None:
        for dev in list(self._outs.values()) + list(self._ins.values()):
            try:
                dev.close()
            except Exception:
                pass
        self._outs.clear()
        self._ins.clear()


class GpioInputDevice:
    """GND 방식: 버튼 C → GND, NC → 입력 핀(내부 풀업). 출력은 하지 않는다.

    read_in 은 핀의 실제 전압을 준다: False(LOW) = 회로 닫힘 = 버튼 풀림, True(HIGH) = 열림 = 눌림 · 단선.
    (gpiozero 는 풀업 입력의 value 를 뒤집어 LOW 를 1 로 주므로, 실제 전압인 pin.state 를 읽는다.)
    """
    pin = staticmethod(gpio_pin)

    def __init__(self, port: str = GPIO_PORT):
        import gpiozero
        self._gz = gpiozero
        self.port = port
        self._ins: dict[str, object] = {}

    def set_out(self, line: str, value: bool) -> None:
        raise RuntimeError("GND 방식은 출력하지 않습니다")

    def read_in(self, line: str) -> bool:
        dev = self._ins.get(line)
        if dev is None:
            dev = self._ins[line] = self._gz.DigitalInputDevice(self.pin(line), pull_up=True)
        return bool(dev.pin.state)

    def close(self) -> None:
        for dev in list(self._ins.values()):
            try:
                dev.close()
            except Exception:
                pass
        self._ins.clear()


def _gpio_port(desc: str) -> dict:
    return {"port": GPIO_PORT, "vid": None, "pid": None, "serial": "", "location": "", "desc": desc}


def gpio_setup(out_pin: int, in_pin: int, device_cls=GpioLoopDevice) -> dict:
    """루프 방식으로 EStop 에 넘길 설정: lister · opener · 선 조합 (스위치 등록은 이 한 조합만 확인)."""
    port = _gpio_port(f"라즈베리 파이 GPIO{out_pin}→GPIO{in_pin}")
    return {"kind": "gpio",
            "lister": lambda: [dict(port)],
            "opener": lambda name: device_cls(name, out_pin, in_pin),
            "line_pairs": [(f"gpio{out_pin}", f"gpio{in_pin}")]}


def gpio_input_setup(pin: int, device_cls=GpioInputDevice) -> dict:
    """GND 방식으로 EStop 에 넘길 설정. 선 조합은 ('gnd', 'gpio17') — 버튼 C 가 GND, NC 가 입력 핀."""
    port = _gpio_port(f"라즈베리 파이 GPIO{pin} (C→GND, NC→GPIO{pin})")
    return {"kind": "gpio_input",
            "lister": lambda: [dict(port)],
            "opener": lambda name: device_cls(name),
            "line_pairs": [("gnd", f"gpio{pin}")]}


def gpio_input_cfg(pin: int) -> dict:
    """--estop-gpio-input 으로 핀을 정하면 등록 없이 바로 이 설정으로 감시한다."""
    return {"kind": "gpio_input", "port": GPIO_PORT, "vid": None, "pid": None, "serial": "", "location": "",
            "desc": f"라즈베리 파이 GPIO{pin} (C→GND, NC→GPIO{pin})", "out": "gnd", "in": f"gpio{pin}", "settle_s": 0.02}


def _check_pin(pin: int) -> int:
    if not 4 <= pin <= 27:
        raise ValueError(f"GPIO{pin} 는 쓸 수 없습니다 — BCM 4~27 중에서 고르십시오 (권장 17)")
    return pin


def parse_gpio_pins(text: str) -> tuple[int, int]:
    """'17,27' → (17, 27). BCM 번호. 0·1(HAT EEPROM) · 2·3(I2C, 외부 풀업 있음)은 쓰지 않는다."""
    try:
        out_pin, in_pin = (int(v) for v in text.replace(" ", "").split(","))
    except ValueError:
        raise ValueError("--estop-gpio 는 'OUT,IN' 형식의 BCM 번호입니다 (예: 17,27)") from None
    _check_pin(out_pin)
    _check_pin(in_pin)
    if out_pin == in_pin:
        raise ValueError("출력 핀과 입력 핀은 달라야 합니다")
    return out_pin, in_pin


def parse_gpio_pin(text: str) -> int:
    """'17' → 17 (BCM 번호, --estop-gpio-input)."""
    try:
        pin = int(str(text).strip())
    except ValueError:
        raise ValueError("--estop-gpio-input 은 BCM 핀 번호 하나입니다 (예: 17)") from None
    return _check_pin(pin)


def list_serial_ports() -> list[dict]:
    from serial.tools import list_ports
    return [{"port": p.device, "vid": p.vid, "pid": p.pid, "serial": p.serial_number or "",
             "location": p.location or "", "desc": p.description or ""} for p in list_ports.comports()]


def match_port(saved: dict, ports: list[dict]) -> dict | None:
    """저장한 어댑터를 지금 포트 목록에서 찾는다 (COM 번호가 바뀌어도 USB 정보로)."""
    if saved.get("vid") is None:
        return next((p for p in ports if p["port"] == saved.get("port")), None)
    same = [p for p in ports if p.get("vid") == saved.get("vid") and p.get("pid") == saved.get("pid")]
    if saved.get("serial"):                          # 일련번호가 있는 어댑터: 같은 번호만 인정
        return next((p for p in same if p.get("serial") == saved["serial"]), None)
    for key in ("location", "port"):
        hit = next((p for p in same if saved.get(key) and p.get(key) == saved[key]), None)
        if hit:
            return hit
    return same[0] if len(same) == 1 else None      # 다른 USB 구멍에 꽂음 — 회로 검사가 진짜인지 다시 확인한다


# ---------------------------------------------------------------- 능동 회로 검사
class LoopChecker:
    """한 번의 검사 = 출력선을 켜고 · 끄는 두 반쪽(순서는 무작위). 두 반쪽 모두 입력선이 따라와야 통과.

    반쪽 통과 = 입력선이 바뀐 값에 도달한 뒤 CONFIRM_READS 번 더 읽어도 그대로일 것 (잡음이 우연히 맞는 것을 거름).
    입력선이 한쪽 값에 붙어 있으면 반드시 한 반쪽이 실패하고, 떠 있는(잡음) 입력은 거의 통과하지 못한다.
    """
    CONFIRM_READS = 4
    POLL_S = 0.002

    def __init__(self, dev, out_line: str, in_line: str, settle_s: float = 0.04,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep, rng=None):
        self.dev, self.out_line, self.in_line = dev, out_line, in_line
        self.settle_s = settle_s
        self.clock, self.sleep = clock, sleep
        self.rng = rng or random.Random()

    def _half(self, bit: bool) -> float | None:
        self.dev.set_out(self.out_line, bit)
        t0 = self.clock()
        while True:
            if self.dev.read_in(self.in_line) == bit:
                reached = self.clock() - t0
                for _ in range(self.CONFIRM_READS):          # 도달한 뒤에도 같은 값을 유지해야 진짜 회로
                    self.sleep(self.POLL_S)
                    if self.dev.read_in(self.in_line) != bit:
                        return None
                return reached
            if self.clock() - t0 >= self.settle_s:
                return None
            self.sleep(self.POLL_S)

    def check(self) -> tuple[bool, float]:
        first = self.rng.random() < 0.5
        a = self._half(first)
        b = self._half(not first)
        return (a is not None and b is not None), max(a or 0.0, b or 0.0)


class InputChecker:
    """GND 방식 검사: 입력 핀을 READS 번 읽어 모두 LOW 여야 통과 (한 번이라도 HIGH = 열림).

    LoopChecker 와 같은 check() → (통과, 걸린 시간) 을 준다. 연속 실패 · 연속 통과 판정은 EStop 이 똑같이 한다.
    능동 검사가 아니어서 '신호선이 GND 에 닿음(늘 LOW)' 고장은 '풀림'과 구별할 수 없다.
    """
    READS = 3
    POLL_S = 0.002

    def __init__(self, dev, in_line: str, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.dev, self.in_line = dev, in_line
        self.clock, self.sleep = clock, sleep

    def check(self) -> tuple[bool, float]:
        t0 = self.clock()
        for k in range(self.READS):
            if k:
                self.sleep(self.POLL_S)
            if self.dev.read_in(self.in_line):          # HIGH = 열림 (눌림 · 단선)
                return False, self.clock() - t0
        return True, self.clock() - t0


# ---------------------------------------------------------------- --mock 용 가상 회로
class MockSwitchWorld:
    """가상 비상정지 회로: RTS → (NC 버튼) → CTS. pressed · plugged 를 화면에서 바꿔 시험한다."""
    PORT = "MOCK-ESTOP"

    def __init__(self):
        self.pressed = False
        self.plugged = True
        self.out = {"rts": False, "dtr": False}

    def lister(self) -> list[dict]:
        return [{"port": self.PORT, "vid": 0x1A86, "pid": 0x7523, "serial": "", "location": "mock",
                 "desc": "가상 비상정지 어댑터 (--mock)"}] if self.plugged else []

    def opener(self, port: str):
        if not self.plugged or port != self.PORT:
            raise OSError("가상 어댑터 없음")
        return _MockLoopDevice(self)


class _MockLoopDevice:
    def __init__(self, world: MockSwitchWorld):
        self.w = world

    def set_out(self, line, value):
        if not self.w.plugged:
            raise OSError("분리됨")
        self.w.out[line] = bool(value)

    def read_in(self, line):
        if not self.w.plugged:
            raise OSError("분리됨")
        return self.w.out["rts"] if (line == "cts" and not self.w.pressed) else False

    def close(self):
        pass


# ---------------------------------------------------------------- 비상정지 본체
class EStop:
    TRIP_AFTER_FAILS = 2       # 연속 실패 검사 수 → 정지 (USB 지연 한 번에 멈추지 않게, 약 0.1초)
    CLOSE_AFTER_OKS = 5        # 정상으로 인정하려면 연속 통과 검사 수 (시작 · 다시 꽂음 · 버튼 풀림)
    RESET_STABLE_S = 0.5       # 해제하려면 회로가 이 시간 동안 계속 정상이어야 함
    WATCHDOG_S = 0.8           # 감시 스레드가 이 시간 넘게 멈추면 정지
    STOP_FAST_S = 0.05         # 로봇 확인 응답 전: STOP 재전송 간격
    STOP_FAST_FOR = 3.0        #   … 이 시간 동안 (그 뒤에는 STOP_KEEP_S 간격)
    STOP_KEEP_S = 1.0          # 정지 중 유지 전송 (micro:bit 재부팅 대비)
    REOPEN_S = 1.0             # 어댑터를 다시 찾는 간격
    PAIR_CHECKS = 12           # 등록 ①: 이만큼 연속 통과해야 회로로 인정
    PAIR_OPEN_FAILS = 3        # 등록 ②: 이만큼 연속 실패하면 '버튼으로 열림'
    PAIR_RELEASE_S = 1.0       # 등록 ③: 이 시간 동안 계속 정상이어야 완료
    PAIR_STEP_S = 30.0         # 등록 ②·③ 제한 시간
    SCAN_SETTLE_S = 0.08       # 등록 중 검사 대기 (넉넉하게)
    CYCLE_S = 0.02             # 감시 주기 (검사 1회 + 쉬는 시간) — USB 를 과하게 쓰지 않게

    def __init__(self, link, cfg: dict | None = None, log: Callable[[str, str], None] | None = None,
                 lister: Callable[[], list[dict]] = list_serial_ports, opener: Callable[[str], object] = SerialLoopDevice,
                 exclude_ports: Callable[[], set] = lambda: set(), on_save: Callable[[dict | None], None] | None = None,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep, rng=None,
                 mock_world: MockSwitchWorld | None = None, kind: str = "serial",
                 line_pairs: list[tuple[str, str]] | None = None):
        self.link = link
        self.kind = kind                      # serial (USB-시리얼 어댑터) | gpio (GPIO 루프) | gpio_input (GPIO GND 방식)
        self.is_gpio = kind.startswith("gpio")
        self.line_pairs = list(line_pairs or LINE_PAIRS)
        self.dev_ko = "GPIO" if self.is_gpio else "어댑터"                      # 원래 링크 (STOP 은 차단 없이 바로 보냄)
        self.cfg = dict(cfg) if cfg else None
        self.log = log or (lambda d, t: None)
        self.lister, self.opener = lister, opener
        self.exclude_ports = exclude_ports
        self.on_save = on_save or (lambda c: None)
        self.clock, self.sleep = clock, sleep
        self.rng = rng or random.Random()
        self.mock_world = mock_world
        self._lock = threading.RLock()

        self.latched = False
        # 시작 직후에는 스위치를 한 번 '정상(풀림)'으로 확인하기 전까지 정지 창(잠금)을 걸지 않는다.
        # 그동안 로봇 명령은 allow() 가 막고, 이유는 기록 · 알람 줄 · 상태 점검 창으로 알린다.
        self.armed = False
        self.home_blocked = False             # 시작할 때 버튼이 눌려 있다가 풀림 → 로봇을 스스로 움직이지 않음
        self._open_before_arm = False
        self._prearm_key = ""
        self.sources: set[str] = set()
        self.reason = ""
        self.tripped_at = 0.0
        self.robot_ack = False
        self._stop_tx = 0.0

        self.input = "absent" if self.cfg else "unpaired"
        self.input_detail = "" if self.cfg else "비상정지 스위치가 등록되지 않았습니다"
        self.device = None
        self.checker: LoopChecker | None = None
        self.port_now = ""
        self._fails = 0
        self._oks = 0
        self._ok_since: float | None = None
        self._last_open_try = -1e9
        self._last_cycle = clock()
        self.cycles = 0
        self.latency_ms: float | None = None
        self.blocked = 0
        self._last_block_log = -1e9

        self.pairing: dict | None = None
        self._pair_cmd: str | None = None
        self._pair_devs: dict[str, object] = {}
        self._pair_queue: list = []
        self._pair_cands: list[dict] = []
        self._pair_open_err = ""

        self.running = True
        self._thread: threading.Thread | None = None

    # ---- 수명 ----
    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True, name="estop")
            self._thread.start()

    def close(self) -> None:
        self.running = False
        self._drop_device()
        self._pair_close_all()

    def _loop(self) -> None:
        while self.running:
            try:
                self.tick()
            except Exception as exc:              # 감시 코드 자체의 오류도 정지로
                self._drop_device()
                self._set_input("fault", f"감시 코드 오류 ({exc.__class__.__name__}) — 프로그램을 다시 시작하십시오. 계속되면 터미널에 나온 내용을 개발자에게 보내 주십시오")
                self._problem("fault", f"비상정지 감시 오류 ({exc.__class__.__name__}) — 안전을 위해 정지했습니다")
                self.sleep(0.2)

    # ---- 시작 확인 (정지 창 없이) ----
    def _problem(self, source: str, detail: str) -> None:
        """스위치 · 회로 문제. 한 번 정상으로 확인된 뒤(armed)라면 정지 잠금, 시작 직후라면 잠그지 않고 알리기만 한다.

        시작 직후에도 로봇은 움직이지 않는다: allow() 가 '회로 정상' 전에는 모든 동작 명령을 막는다.
        """
        if self.armed:
            self.trip(source, detail)
            return
        self._open_before_arm = True                  # 확인 전 문제가 있었음 → 확인돼도 로봇을 스스로 움직이지 않음
        key = f"{self.input}|{self.input_detail}"
        if key != self._prearm_key:                   # 같은 내용은 한 번만 기록 (다시 찾기마다 쌓이지 않게)
            self._prearm_key = key
            self._send_stop()                         # 이전 실행의 동작이 남아 있어도 멈춤 (창은 띄우지 않음)
            self.log("SYS", f"[비상정지] 스위치 확인 전 — {self.input_detail}. 확인될 때까지 로봇 명령은 막힙니다")  # 알람 줄은 따로 표시 (연결되면 저절로 사라짐)

    def _arm(self) -> None:
        """스위치가 처음으로 '풀림 · 회로 정상'으로 확인됨 → 이제부터 문제가 생기면 정지 잠금."""
        if self.armed:
            return
        self.armed = True
        self._prearm_key = ""
        if self._open_before_arm:
            self.home_blocked = True
            self.log("SYS", "[비상정지] 스위치가 정상으로 확인돼 감시를 시작합니다 — 로봇은 스스로 움직이지 않습니다. 요청하면 그때 움직입니다")
        else:
            self.log("SYS", "[비상정지] 스위치 정상 확인 — 감시를 시작합니다")

    # ---- 정지 잠금 ----
    def trip(self, source: str, detail: str) -> None:
        with self._lock:
            new_source = source not in self.sources
            self.sources.add(source)
            if not self.latched:
                self.latched = True
                self.reason = detail
                self.tripped_at = self.clock()
                self.robot_ack = False
                self._send_stop()                 # 기록보다 먼저 보낸다
                why = self.input_detail if source in ("device", "button", "fault", "watchdog") else ""
                self.log("ERR", f"[비상정지] {detail} — 로봇 동작을 모두 막았습니다" + (f". {why}" if why else ""))
            elif new_source:
                self._send_stop()

    def _send_stop(self) -> None:
        self._stop_tx = self.clock()
        try:
            self.link.send("STOP")
        except Exception:
            pass

    def reset_check(self) -> tuple[bool, str]:
        with self._lock:
            if not self.latched:
                return True, ""
            if self.pairing and self.pairing["step"] in ("starting", "scan", "press", "release"):
                return False, "스위치 등록 중이라 해제할 수 없습니다 — 등록을 끝내거나 [등록 취소]를 누른 뒤 해제하십시오"
            if self.cfg:
                if self.input == "open":
                    return False, "비상정지 버튼이 눌려 있습니다 — 버튼을 돌려서 푸십시오"
                if self.input == "absent":
                    return False, f"비상정지 스위치가 연결되지 않았습니다 — {self.input_detail or self._check_hint()}"
                if self.input == "fault":
                    return False, f"비상정지 회로 이상 — {self.input_detail}"
                if self.input != "closed" or self._ok_since is None \
                        or self.clock() - self._ok_since < self.RESET_STABLE_S:
                    return False, "버튼 회로가 0.5초 동안 정상인지 확인하는 중입니다 — 잠시 뒤 다시 누르십시오"
            return True, ""

    def reset(self) -> tuple[bool, str]:
        """작업자의 해제. 로봇은 움직이지 않는다 (움직임은 따로 [대기 복귀] 명령)."""
        with self._lock:
            ok, why = self.reset_check()
            if ok and self.latched:
                self.latched = False
                self.sources.clear()
                self.reason = ""
                self.log("SYS", "[비상정지] 해제 — 작업자가 안전을 확인했습니다")
            return ok, why

    def allow(self, cmd: str) -> bool:
        head = cmd.strip().split(",")[0].upper()
        if head in ALLOWED_WHILE_STOPPED:
            return True
        with self._lock:
            if self.latched:
                return False
            if self.cfg and self.input != "closed":    # 등록된 스위치를 아직 확인하지 못함 (시작 직후 등)
                return False
            return True

    def block_reason(self) -> str:
        if self.latched:
            return f"비상정지 중 ({self.reason or '정지'}) — 주변을 확인한 뒤 [정지 해제 · 대기 복귀]를 누르십시오"
        if self.cfg and self.input != "closed":
            if self.input_detail and self.input not in ("checking", "closed"):
                return f"비상정지 스위치를 아직 확인하지 못했습니다 ({INPUT_KO.get(self.input, self.input)}: {self.input_detail})"
            return "비상정지 스위치 회로를 아직 확인하지 못했습니다 — 스위치 연결을 확인하고 잠시 기다리십시오"
        return ""

    def note_blocked(self, cmd: str) -> None:
        self.blocked += 1
        now = self.clock()
        if now - self._last_block_log > 2.0:
            self._last_block_log = now
            self.log("ERR", f"[비상정지] {cmd.split(',')[0]} 명령을 막았습니다 — {self.block_reason()}")

    def note_rx(self, line: str) -> bool:
        """로봇 응답을 본다. True 면 작업 기록에 넘기지 않는다 (정지 확인용 ACK)."""
        with self._lock:
            if line == "READY":                    # micro:bit 재부팅 → 펌웨어의 정지 상태가 사라짐
                if self.latched:
                    self.robot_ack = False
                    self._send_stop()
                    self.log("SYS", "[비상정지] 로봇이 다시 켜져 STOP 을 다시 보냈습니다")
                return False
            if not self.latched and line == "ERR,STOPPED":   # 보드의 A+B 비상정지 등 펌웨어가 스스로 정지한 상태
                self.trip("robot", "micro:bit 가 정지 상태입니다 (보드 A+B 비상정지)")
                return False
            if self.latched and line in ("ACK", "ERR,STOPPED", "ERR,ABORTED"):
                if not self.robot_ack:
                    self.robot_ack = True
                    self.log("SYS", "[비상정지] 로봇이 정지 명령을 받았습니다")
                return line == "ACK"
            return False

    def prearm_problem(self) -> bool:
        """시작 뒤 아직 스위치를 정상으로 확인하지 못했고, 지금 문제(없음 · 열림 · 이상)가 보임."""
        return bool(self.cfg) and not self.armed and self.input in ("absent", "open", "fault")

    def robot_connected(self) -> None:
        """로봇 USB 가 (다시) 연결됨 — 정지 중이면 STOP 부터. 확인 전 문제가 있어도 STOP (창은 없음)."""
        with self._lock:
            if not self.latched and self.prearm_problem():
                self._send_stop()
                return
            if self.latched:
                self.robot_ack = False
                self._send_stop()
                self.log("SYS", "[비상정지] 로봇이 연결돼 STOP 을 먼저 보냈습니다 (정지 유지)")

    def watchdog(self) -> None:
        """작업 루프가 주기적으로 부름: 감시 스레드가 멈췄으면 정지."""
        if self.armed and self.cfg and self._thread is not None and self.clock() - self._last_cycle > self.WATCHDOG_S:
            self._set_input("fault", "비상정지 감시가 0.8초 넘게 멈췄습니다 — PC 가 너무 바쁘거나 멈춘 것입니다. "
                                     "무거운 프로그램을 닫고, 계속되면 프로그램을 다시 시작하십시오. 계속되면 터미널에 나온 내용을 개발자에게 보내 주십시오")
            self.trip("watchdog", "비상정지 감시가 응답하지 않습니다 — 안전을 위해 정지")

    # ---- 한 주기 ----
    def tick(self) -> None:
        t0 = self.clock()
        cmd, self._pair_cmd = self._pair_cmd, None
        if cmd == "start":
            self._pair_begin()
        elif cmd == "cancel":
            self._pair_end("cancelled", "등록을 취소했습니다")
        paced = True
        if self.pairing and self.pairing["step"] in ("scan", "press", "release"):
            paced = self.pairing["step"] != "scan"          # 찾기는 쉬지 않고, 누르기·풀기 확인은 주기에 맞춤
            self._pair_tick()
        elif self.cfg:
            self._monitor_tick()
        if paced:
            left = self.CYCLE_S - (self.clock() - t0)
            if left > 0:
                self.sleep(left)
        self._stop_keepalive()
        self._last_cycle = self.clock()

    def _stop_keepalive(self) -> None:
        with self._lock:
            if not self.latched:
                return
            now = self.clock()
            fast = not self.robot_ack and now - self.tripped_at < self.STOP_FAST_FOR
            if now - self._stop_tx >= (self.STOP_FAST_S if fast else self.STOP_KEEP_S):
                self._send_stop()

    def _set_input(self, state: str, detail: str) -> None:
        if state != self.input:
            self.input = state
            if state != "closed":
                self._ok_since = None
        self.input_detail = detail

    def _drop_device(self) -> None:
        dev, self.device, self.checker = self.device, None, None
        if dev is not None:
            try:
                dev.close()
            except Exception:
                pass

    def _monitor_tick(self) -> None:
        now = self.clock()
        if self.checker is None:
            if now - self._last_open_try < self.REOPEN_S:
                self.sleep(0.02)
                return
            self._last_open_try = now
            p = match_port(self.cfg, self._ports())
            if p is None:
                self._set_input("absent", f"{self.dev_ko}({self.cfg.get('desc') or self.cfg.get('port')})를 찾을 수 없습니다 — "
                                          f"{self._check_hint()}")
                self._problem("device", f"비상정지 스위치 {self.dev_ko}가 연결되지 않았습니다")
                return
            try:
                dev = self.opener(p["port"])
            except GpioWiringError as exc:               # 배선이 방식과 다름 — 출력하지 않고 정지
                self._set_input("fault", str(exc))
                self._problem("device", "비상정지 GPIO 배선이 실행 방식과 맞지 않습니다 — 출력을 멈췄습니다")
                return
            except Exception as exc:
                where = "GPIO" if self.is_gpio else p["port"]
                self._set_input("absent", f"{where} 를 열 수 없습니다 ({exc.__class__.__name__}) — {self._check_hint()}")
                self._problem("device", f"비상정지 스위치 {self.dev_ko}를 열 수 없습니다")
                return
            self.device, self.port_now = dev, p["port"]
            self.checker = self._checker(dev, self.cfg["out"], self.cfg["in"], float(self.cfg.get("settle_s", 0.04)))
            self._fails = self._oks = 0
            self._set_input("checking", "회로 확인 중")
            self.log("SYS", f"[비상정지] 스위치 {self.dev_ko} 연결 ({p['port']} · {line_ko(self.cfg['out'])}→{line_ko(self.cfg['in'])})")
        try:
            ok, lat = self.checker.check()
        except Exception as exc:
            self._drop_device()
            self._set_input("absent", f"{self.dev_ko} 분리 · 오류 ({exc.__class__.__name__}) — {self._check_hint()}")
            self._problem("device", f"비상정지 스위치 {self.dev_ko}가 분리됐거나 읽을 수 없습니다")
            return
        self.cycles += 1
        with self._lock:
            if ok:
                self._fails = 0
                self._oks += 1
                self.latency_ms = round(lat * 1000, 1)
                if self.input != "closed" and self._oks >= self.CLOSE_AFTER_OKS:
                    self._set_input("closed", "버튼 풀림 · 회로 정상")
                    self._arm()
                if self.input == "closed" and self._ok_since is None:
                    self._ok_since = self.clock()
            else:
                self._fails += 1
                self._oks = 0
                self._ok_since = None
                if self._fails >= self.TRIP_AFTER_FAILS:
                    self._set_input("open", "회로 열림 — 버튼이 눌렸거나 배선이 끊겼습니다. 버튼을 돌려서 풀고, "
                                           "풀려 있는데도 그대로면 버튼 배선을 확인하십시오")
                    self._problem("button", "비상정지 버튼이 눌렸습니다 (또는 배선 끊김)")

    def _checker(self, dev, out_line: str, in_line: str, settle_s: float):
        if out_line == "gnd":                            # GND 방식: 읽기만
            return InputChecker(dev, in_line, clock=self.clock, sleep=self.sleep)
        return LoopChecker(dev, out_line, in_line, settle_s, clock=self.clock, sleep=self.sleep, rng=self.rng)

    def wiring_hint(self) -> str:
        """GPIO 방식의 배선 안내 (화면 · 기록용). 어댑터 방식은 빈 문자열."""
        if not self.is_gpio:
            return ""
        o, i = (self.cfg["out"], self.cfg["in"]) if self.cfg else self.line_pairs[0]
        if o == "gnd":
            return (f"버튼 C → GND(물리 6번 등), NC → {pin_label(i)} · 내부 풀업, NO 는 연결 안 함. "
                    f"LOW = 풀림, HIGH = 눌림 또는 단선 → 정지")
        return (f"{pin_label(o)} → 1kΩ → 버튼 C, NC → {pin_label(i)} · 내부 풀다운, NO 는 연결 안 함. "
                f"GND · 3.3V · 5V 핀은 쓰지 않음")

    def _gpio_err(self, what: str, exc: Exception) -> str:
        if isinstance(exc, GpioWiringError):
            return str(exc)
        return f"GPIO 를 {what} ({exc.__class__.__name__}) — {self._check_hint()}"

    def _check_hint(self) -> str:
        if self.is_gpio:
            return gpio_unavailable() or "다른 프로그램이 그 핀을 쓰고 있지 않은지 확인하십시오"
        return ("어댑터 USB 가 꽂혀 있는지, 다른 프로그램이 그 포트를 쓰지 않는지 확인하십시오. "
                "다른 어댑터로 바꿨다면 [스위치 등록]을 다시 하십시오")

    def _ports(self) -> list[dict]:
        excl = set(self.exclude_ports() or ())
        mac = sys.platform == "darwin" and not self.is_gpio   # 맥의 블루투스 · 디버그 콘솔 포트(USB 아님)는 검사하지 않음
        return [p for p in self.lister() if p.get("vid") != MICROBIT_VID and p["port"] not in excl
                and not (mac and p.get("vid") is None)]

    # ---- 스위치 등록 ----
    def pair_start(self) -> tuple[bool, str]:
        with self._lock:
            if self.pairing and self.pairing["step"] in ("starting", "scan", "press", "release"):
                return False, "이미 등록 중입니다 — 화면의 안내를 따르거나 [등록 취소]를 누르십시오"
            self.trip("pairing", "비상정지 스위치 등록 중 — 로봇 정지")
            self.pairing = {"step": "starting", "msg": "어댑터를 찾는 중입니다", "found": 0, "port": "", "lines": ""}
            self._pair_cmd = "start"
            return True, "등록을 시작합니다 — 버튼이 풀린 상태인지 확인하십시오"

    def pair_cancel(self) -> tuple[bool, str]:
        with self._lock:
            if not self.pairing or self.pairing["step"] not in ("starting", "scan", "press", "release"):
                return False, "등록 중이 아닙니다 — 등록이 이미 끝났거나 취소됐습니다"
            self._pair_cmd = "cancel"
            return True, "등록을 취소합니다"

    def unpair(self) -> tuple[bool, str]:
        with self._lock:
            if not self.latched and self.armed:          # 확인 전(시작 직후)에는 로봇 명령이 막혀 있어 바로 지울 수 있음
                return False, "로봇이 정지된 상태에서만 등록을 지울 수 있습니다 — 먼저 비상정지를 누르십시오"
            if not self.armed:                          # 확인 전에 지움 (버튼이 눌려 있을 수도 있음) → 로봇은 스스로 움직이지 않음
                self.home_blocked = True
            self.cfg = None
            self._drop_device()
            self._set_input("unpaired", "비상정지 스위치가 등록되지 않았습니다")
            self.port_now = ""
            self.on_save(None)
            self.log("ERR", "[비상정지] 스위치 등록을 지웠습니다 — 물리 버튼 감시가 꺼졌습니다. 다시 쓰려면 [스위치 등록]을 하십시오")
            return True, "스위치 등록을 지웠습니다"

    def _pair_begin(self) -> None:
        self._drop_device()
        self._pair_close_all()
        ports = self._ports()
        self._pair_queue = [(p, pair) for p in ports for pair in self.line_pairs]
        self._pair_cands = []
        self._pair_open_err = ""
        what = (f"GPIO {', '.join(f'{line_ko(o)}→{line_ko(i)}' for o, i in self.line_pairs)} 회로를"
                if self.is_gpio else f"어댑터 {len(ports)}개의 선 조합을")
        self.pairing = {"step": "scan", "msg": f"{what} 검사하는 중입니다 (버튼은 풀어 두십시오)",
                        "found": 0, "port": "", "lines": "", "ports": [p["port"] for p in ports]}
        self.log("SYS", f"[비상정지 등록] 시작 — {'GPIO' if self.is_gpio else f'시리얼 포트 {len(ports)}개'} 검사")
        if not ports:
            self._pair_end("failed", "USB-시리얼 어댑터를 찾지 못했습니다 — 어댑터를 PC 에 꽂으십시오")

    def _pair_dev(self, port: str):
        if port not in self._pair_devs:
            self._pair_devs[port] = self.opener(port)
        return self._pair_devs[port]

    def _pair_tick(self) -> None:
        step = self.pairing["step"]
        now = self.clock()
        if step == "scan":
            if not self._pair_queue:
                self._pair_scan_done()
                return
            p, (o, i) = self._pair_queue.pop(0)
            try:
                dev = self._pair_dev(p["port"])
            except Exception as exc:                        # 다른 프로그램이 쓰는 포트 등 — 건너뜀
                self._pair_queue = [(q, pr) for q, pr in self._pair_queue if q["port"] != p["port"]]
                if self.is_gpio:
                    self._pair_open_err = self._gpio_err("열 수 없습니다", exc)
                return
            chk = self._checker(dev, o, i, self.SCAN_SETTLE_S)
            lat_max = 0.0
            try:
                for k in range(self.PAIR_CHECKS):
                    ok, lat = chk.check()
                    if not ok:
                        return
                    lat_max = max(lat_max, lat)
            except Exception as exc:
                if self.is_gpio:
                    self._pair_open_err = self._gpio_err("읽을 수 없습니다", exc)
                return
            self._pair_cands.append({"port": p, "out": o, "in": i, "checker": chk, "fails": 0, "lat": lat_max})
            self.pairing["found"] = len(self._pair_cands)
        elif step == "press":
            if now > self.pairing["deadline"]:
                self._pair_end("failed", "버튼을 누르지 않았거나, 찾은 회로가 버튼과 연결되지 않았습니다 (점퍼선일 수 있습니다) — "
                                              "버튼의 NC 접점에 연결했는지 확인하고 [스위치 등록]을 다시 하십시오")
                return
            opened = []
            for c in self._pair_cands:
                try:
                    ok, lat = c["checker"].check()
                except Exception:
                    ok, lat = False, 0.0
                c["fails"] = 0 if ok else c["fails"] + 1
                if ok:
                    c["lat"] = max(c["lat"], lat)
                if c["fails"] >= self.PAIR_OPEN_FAILS:
                    opened.append(c)
            if len(opened) > 1:
                self._pair_end("failed", "여러 회로가 함께 열렸습니다 — 비상정지 버튼만 어댑터에 연결하십시오")
            elif opened:
                c = opened[0]
                self._pair_cands = [c]
                self.pairing.update(step="release", deadline=now + self.PAIR_STEP_S, ok_since=None,
                                    port=c["port"]["port"], lines=f"{line_ko(c['out'])}→{line_ko(c['in'])}",
                                    msg="버튼이 눌린 것을 확인했습니다 — 이제 버튼을 돌려서 푸십시오")
                self.log("SYS", f"[비상정지 등록] ② 눌림 확인 ({c['port']['port']} {self.pairing['lines']})")
        elif step == "release":
            if now > self.pairing["deadline"]:
                self._pair_end("failed", "버튼을 풀지 않았거나 회로가 다시 닫히지 않았습니다 — 배선을 확인하십시오")
                return
            c = self._pair_cands[0]
            try:
                ok, lat = c["checker"].check()
            except Exception:
                self._pair_end("failed", "어댑터가 분리됐습니다 — 어댑터를 다시 꽂고 [스위치 등록]을 다시 하십시오")
                return
            if not ok:
                self.pairing["ok_since"] = None
                return
            c["lat"] = max(c["lat"], lat)
            if self.pairing["ok_since"] is None:
                self.pairing["ok_since"] = now
            elif now - self.pairing["ok_since"] >= self.PAIR_RELEASE_S:
                self._pair_finish(c)

    def _pair_scan_done(self) -> None:
        n = len(self._pair_cands)
        keep = {c["port"]["port"] for c in self._pair_cands}
        for port in list(self._pair_devs):
            if port not in keep:
                self._close_pair_dev(port)
        if not n and self.is_gpio:
            self._pair_end("failed", self._pair_open_err or (
                f"회로가 닫혀 있지 않습니다 — 버튼이 풀려 있는지, 배선이 [{self.wiring_hint()}] 와 같은지, "
                f"핀 번호가 BCM 번호인지 확인하십시오"))
            return
        if not n:
            self._pair_end("failed", "신호가 되돌아오는 회로가 없습니다 — 버튼이 풀려 있는지, NC 접점(보통 빨간 표시)에 "
                                     "연결했는지, 어댑터의 출력선(RTS/DTR)과 입력선(CTS/DSR/DCD)에 연결했는지 확인하십시오")
            return
        self.pairing.update(step="press", deadline=self.clock() + self.PAIR_STEP_S, found=n,
                            msg=f"회로 {n}개를 찾았습니다 — 이제 비상정지 버튼을 누르십시오")
        self.log("SYS", f"[비상정지 등록] ① 회로 {n}개 찾음 — 버튼 누르기를 기다림")

    def _pair_finish(self, c: dict) -> None:
        p = c["port"]
        settle = round(min(0.08, max(0.02, c["lat"] * 3 + 0.01)), 3)
        cfg = {"kind": self.kind, "port": p["port"], "vid": p.get("vid"), "pid": p.get("pid"), "serial": p.get("serial", ""),
               "location": p.get("location", ""), "desc": p.get("desc", ""), "out": c["out"], "in": c["in"],
               "settle_s": settle}
        dev = self._pair_devs.pop(p["port"])
        self._pair_close_all()
        self.cfg = cfg
        self.device, self.port_now = dev, p["port"]
        self.checker = self._checker(dev, c["out"], c["in"], settle)
        self._fails, self._oks = 0, self.CLOSE_AFTER_OKS
        self._set_input("closed", "버튼 풀림 · 회로 정상")
        self.armed = True                                # 등록 중에는 이미 정지 잠금 — 등록 뒤부터 감시
        self._ok_since = self.clock()
        self.on_save(cfg)
        lines = f"{line_ko(c['out'])}→{line_ko(c['in'])}"
        self.pairing.update(step="done", port=p["port"], lines=lines,
                            msg=f"등록 완료 — {p['port']} {lines} (응답 {c['lat'] * 1000:.0f}ms, 검사 대기 {settle * 1000:.0f}ms)")
        self.log("SYS", f"[비상정지 등록] ③ 완료 — {p['port']} {lines}, 앞으로 이 회로를 계속 감시합니다")

    def _pair_end(self, step: str, msg: str) -> None:
        self._pair_close_all()
        self._pair_queue, self._pair_cands = [], []
        if self.pairing is None:
            self.pairing = {}
        self.pairing.update(step=step, msg=msg)
        self.log("ERR" if step == "failed" else "SYS", f"[비상정지 등록] {msg}")
        self._last_open_try = -1e9                       # 등록돼 있던 스위치는 바로 다시 감시

    def _close_pair_dev(self, port: str) -> None:
        dev = self._pair_devs.pop(port, None)
        if dev is not None:
            try:
                dev.close()
            except Exception:
                pass

    def _pair_close_all(self) -> None:
        for port in list(self._pair_devs):
            self._close_pair_dev(port)

    # ---- 화면용 ----
    def status(self) -> dict:
        with self._lock:
            ok, why = self.reset_check()
            pairing = None
            if self.pairing:
                pairing = {k: v for k, v in self.pairing.items() if k in ("step", "msg", "found", "port", "lines")}
                if "deadline" in self.pairing and self.pairing["step"] in ("press", "release"):
                    pairing["left_s"] = max(0, round(self.pairing["deadline"] - self.clock()))
            cfg = self.cfg or {}
            return {
                "paired": bool(self.cfg),
                "input": self.input,
                "input_ko": INPUT_KO.get(self.input, self.input),
                "connected": bool(self.cfg) and self.input in ("closed", "checking"),   # 화면 맨 위 '연결됨 / 연결 끊김'
                "detail": self.input_detail,
                "port": self.port_now or cfg.get("port", ""),
                "lines": f"{line_ko(cfg['out'])}→{line_ko(cfg['in'])}" if cfg else "",
                "kind": self.kind,
                "wiring": self.wiring_hint(),
                "latched": self.latched,
                "armed": self.armed or not self.cfg,
                "reason": self.reason,
                "sources": sorted(self.sources),
                "since_s": round(self.clock() - self.tripped_at, 1) if self.latched else None,
                "robot_ack": self.robot_ack,
                "reset_ready": ok,
                "reset_why": why,
                "cycles": self.cycles,
                "latency_ms": self.latency_ms,
                "blocked": self.blocked,
                "pairing": pairing,
                "mock": self.mock_world is not None,
                "mock_pressed": self.mock_world.pressed if self.mock_world else None,
                "mock_plugged": self.mock_world.plugged if self.mock_world else None,
            }


class GuardedLink:
    """로봇 링크 앞의 단 하나의 관문: 비상정지 중에는 STOP · PING · VER 만 통과시킨다."""

    def __init__(self, link, estop: EStop):
        self._link = link
        self._estop = estop
        self.block_reason = ""

    def send(self, cmd: str):
        if not self._estop.allow(cmd):
            self.block_reason = self._estop.block_reason() or "비상정지"
            self._estop.note_blocked(cmd)
            return False
        self.block_reason = ""
        return self._link.send(cmd)

    def poll(self) -> list[str]:
        return [line for line in self._link.poll() if not self._estop.note_rx(line.strip())]

    def __getattr__(self, name):
        return getattr(self._link, name)
