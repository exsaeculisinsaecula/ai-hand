"""작업자에게 보이는 오류는 모두 '무엇이 · 왜 — 어떻게 고치는지' 를 담는다.

오류 문구 형식: "<무슨 일 · 이유> — <해결 방법>". 새 오류 문구를 넣을 때 ' — ' 뒤에 할 일을 쓰십시오.
"""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILES = ["handover_app.py", "controller/handover.py", "controller/estop.py", "vision/vlm_bridge.py"]
# 오류를 내보내는 자리: ERR 기록, 거절 응답, 등록 실패, 비상정지 입력 상태, 해제 거절
ERROR_SITE = re.compile(r'(?:\blog|\b_log)\(\s*"ERR"(?:\s+if[^,]*)?,|"ok":\s*False,\s*"reply":|_pair_end\("failed",|'
                        r'_set_input\("(?:absent|fault|open)",|return False, ')
# 문구가 변수로만 들어오고, 그 변수가 이미 해결 방법을 담은 자리
EXEMPT = (
    'f"[비상정지] {es_note}"',                       # _estop_setup 알림 (해결 방법 포함)
    '"RX", raw)',                                     # 로봇 원문 기록 — 바로 뒤에 robot_error_help 설명 기록
    'return False, self.clock() - t0',                # 검사 결과 (문구 아님)
    'f"[비상정지 등록] {msg}"',                        # _pair_end 문구 (이 테스트가 따로 검사)
)


class ErrorMessageFormatTest(unittest.TestCase):
    def test_every_error_says_why_and_what_to_do(self):
        missing = []
        for f in FILES:
            lines = (ROOT / f).read_text(encoding="utf-8").split("\n")
            for i, line in enumerate(lines):
                if not ERROR_SITE.search(line) or any(e in line for e in EXEMPT):
                    continue
                if "—" not in " ".join(lines[i:i + 3]):
                    missing.append(f"{f}:{i + 1}: {line.strip()}")
        self.assertEqual(missing, [], "이유 — 해결 방법 형식이 아닌 오류 문구:\n" + "\n".join(missing))


class HelpTextTest(unittest.TestCase):
    def test_robot_errors_have_reason_and_fix(self):
        from controller.handover import ROBOT_ERRORS, robot_error_help
        for code in list(ROBOT_ERRORS) + ["ERR,SOMETHING_NEW"]:
            why, fix = robot_error_help(code)
            self.assertTrue(why and fix, code)
        self.assertIn("펌웨어", robot_error_help("ERR,UNKNOWN")[1])

    def test_port_hint(self):
        import handover_app as app
        self.assertIn("dialout", app.port_hint(PermissionError(13, "Permission denied: '/dev/ttyACM0'")))
        self.assertIn("다른 프로그램", app.port_hint(OSError("could not open port")))

    def test_vlm_off_hint(self):
        import handover_app as app
        self.assertIn("--no-vlm", app.vlm_off_hint(None))

        class Off:
            status_note = "Ollama 에 연결할 수 없습니다 (URLError) — Ollama 를 켜십시오"
        self.assertEqual(app.vlm_off_hint(Off()), Off.status_note)

    def test_robot_error_reply_on_screen(self):
        from controller.handover import HandoverTask
        from tests.test_handover import FakeLink
        link = FakeLink()
        t = HandoverTask(link)
        t.target = "red"
        t._on_rx("ERR,UNKNOWN")
        self.assertIn("펌웨어가 모르는 명령", t.message)
        self.assertIn("—", t.message)
        self.assertTrue(any("ERR,UNKNOWN:" in row["text"] for row in t.logs))


if __name__ == "__main__":
    unittest.main()
