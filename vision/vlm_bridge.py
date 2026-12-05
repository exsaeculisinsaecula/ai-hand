"""VLM 연결 (로컬 Ollama · Gemma 3 4B) — 요청 문장 이해 + 손 위 공 확인.

역할
  1. 요청 해석: 대시보드 검색창에 입력한 문장을 VLM 이 이해해 빨간/파란/초록 공 중 하나로 정한다
     (글자만, 사진 없음). 답은 JSON 스키마로 강제한다.
  2. 손 위 색: 사진 한 장을 VLM 에 한 번만 보여 주고 "빨간 공 / 파란 공 / 초록 공 / 없음 / 모름" 중
     하나를 JSON 스키마로 답하게 한다 (color_mode="single", 기본). 그 색이 요청한 공이면 GRIP,
     다른 색이면 NG, 없으면 기다림, 모름이면 잠시 뒤 다시 물음.
     예전 방식(color_mode="three")은 팀원 vlm_go/vlm_go.py 의 ask_vlm() 을 고치지 않고 세 색에
     한 번씩 불러 true 인 색을 고른다 — 정확하지만 추론이 세 번이라 약 3배 느림.

Ollama 가 꺼져 있으면 즉시 단어 규칙(parse_request)·색 규칙으로 진행한다 (화면이 멈추지 않도록).
연결 상태는 백그라운드에서 10초마다 다시 확인하므로, 실행 중에 Ollama 를 켜도 자동으로 붙는다.

  ollama pull gemma3:4b
  python handover_app.py --mock
"""
from __future__ import annotations

import base64
from concurrent.futures import Future, ThreadPoolExecutor
import json
import re
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from vision.parts import ASK_AGAIN, LABEL_KO, SUPPORTED, mentioned_colors, parse_request

KO_TO_LABEL = {v: k for k, v in LABEL_KO.items() if k in SUPPORTED}      # 빨간 공→red ...

PART_CUES = {
    "red": "빨간색 공 (붉은색·레드, 사과·딸기·소방차·토마토 색)",
    "blue": "파란색 공 (푸른색·블루, 하늘·바다 색)",
    "green": "초록색 공 (녹색·그린, 풀·나뭇잎·잔디 색)",
}

INTERPRET_PROMPT = """너는 공 전달 로봇의 요청 해석기다. 작업자가 입력한 문장이 아래 공 중 무엇을 원하는지 고른다.
공 목록:
{options}

요청: "{text}"

규칙
- 요청은 한국어 구어체나 영어다. 별명·비유·오타·띄어쓰기 없는 말도 해석한다 (예: "사과 색 공" → 빨간 공).
- "A 말고 B", "A 아니고 B"처럼 부정이 있으면 원하는 쪽(B)을 고른다.
- 색을 짐작할 단서가 전혀 없으면(예: "공 줘", "아무거나") 짐작하지 말고 "모름".
- 목록에 없는 색(노랑 등), 두 가지 이상을 동시에 요구, 공과 무관한 말, 어느 쪽인지 정할 수 없으면 "모름".
JSON 으로만 답한다: {{"part": "{names} / 모름 중 하나", "reason": "짧은 근거"}}"""

# 손 위 공 판정은 팀원 vlm_go/vlm_go.py 의 ask_vlm() 을 고치지 않고 그대로 불러 씀 (프롬프트 · 스키마 · parse_found 포함)
TEAM_VLM_GO = Path(__file__).resolve().parents[1] / "vlm_go" / "vlm_go.py"
_team_mod = None


def team_vlm_go():
    """팀원 vlm_go.py 를 모듈로 불러옴 (한 번만). 파일은 건드리지 않음."""
    global _team_mod
    if _team_mod is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("team_vlm_go", TEAM_VLM_GO)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _team_mod = mod
    return _team_mod


# 여러 정보를 한 번에 관찰 (판정에는 쓰지 않고 화면 표시용, Gemma 3 4B 약 2~2.5초)
DESCRIBE_PROMPT = ("사진은 로봇 손 부분을 찍은 것이다. 보이는 것을 짧게 관찰해 JSON 으로만 답한다. "
                   "object: 손 위나 손가락 사이에 있는 물건이 무엇인지 (예: 빨간 고무공, 없음), "
                   "color: 그 물건의 색, count: 공 개수(숫자), position: 위치 (손바닥 가운데 / 손가락 사이 / 손 밖 등), "
                   "state: 상태 (손바닥 위에 놓임 / 손가락이 쥐고 있음 / 떨어지는 중 / 없음), "
                   "scene: 손 주변에 보이는 것 한 줄, note: 특이사항 한 줄 (없으면 없음).")
DESCRIBE_FIELDS = ("object", "color", "count", "position", "state", "scene", "note")

# 손 위 공 색 — 추론 한 번으로 세 색 · 없음 · 모름 중 하나 (color_mode="single")
PALM_COLOR_PROMPT = """사진은 로봇 손바닥 부분을 찍은 것이다. 손바닥 위나 손가락 사이에 놓인 공의 색을 고른다.
공은 다음 중 하나다.
{options}
- 손 위에 공이 없으면 "없음".
- 공이 두 개 이상이거나, 보이는 색으로 하나를 정할 수 없으면 "모름".
- 손 밖(배경·책상)에 있는 물건은 보지 않는다. 보이는 색만 근거로 하고 짐작하지 않는다.
JSON 으로만 답한다: {{"ball": "{names} / 없음 / 모름 중 하나"}}"""
PALM_NONE, PALM_UNSURE = "없음", "모름"
COLOR_MODES = ("single", "three")

CHECK_PROMPT = """사진은 로봇 손바닥 위를 찍은 것이다. 손 위에 색깔 공이 하나 있다.
공은 다음 중 하나다.
{options}
보이는 색만 근거로 판단하고, 정말 보이지 않으면 "모름"이라고 한다.
JSON 으로만 답한다: {{"seen": "보이는 색 한 줄", "name": "{names} / 모름 중 하나"}}"""


def _norm(t: str) -> str:
    return re.sub(r"\s+", "", str(t or "")).lower()


FILLER = re.compile(r"(공|볼|ball|balls|줘|줘요|주세요|주십시오|줄래|주라|받아|받을게|하나|한개|한\s*개|좀|만|거|것|걸|그거|"
                    r"아무거나|아무|색|색깔|give|me|the|a|an|one|please|pls|can|i|have|want|plz|[을를이가은는도로으]|[.,!?~])",
                    re.I)


def has_clue(text: str) -> bool:
    """'공 줘' 처럼 색을 짐작할 말이 하나도 없으면 False (VLM 이 아무 색이나 고르지 않게)"""
    rest = FILLER.sub(" ", str(text).lower())
    return bool(re.sub(r"\s+", "", rest))


def parse_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            return json.loads(m.group(0).replace("'", '"'))
        except json.JSONDecodeError:
            return {}


def parse_found(raw: str) -> bool | None:
    """{"found": true/false} → bool. 형식이 깨졌으면 true/false 단어로, 그것도 없으면 None."""
    d = parse_json(raw)
    if "found" in d:
        f = d["found"]
        return f is True or str(f).strip().lower() == "true"
    if re.search(r"\btrue\b", raw or "", re.I):
        return True
    if re.search(r"\bfalse\b", raw or "", re.I):
        return False
    return None


def palm_label(ball: str) -> str | None:
    """VLM 답 "빨간 공" · "파란색" · "없음" · "모름" → red/blue/green/"없음"/"모름". 알 수 없으면 None."""
    t = _norm(ball)
    if not t:
        return None
    if "모름" in t or "모르" in t:
        return PALM_UNSURE
    if "없" in t:
        return PALM_NONE
    hits = [l for l, keys in (("red", ("빨", "붉", "red")), ("blue", ("파", "푸", "blue")),
                              ("green", ("초록", "녹", "green"))) if any(k in t for k in keys)]
    return hits[0] if len(hits) == 1 else (PALM_UNSURE if hits else None)


class VlmBridge:
    def __init__(self, model: str = "gemma3:4b", url: str = "http://127.0.0.1:11434",
                 text_timeout: float = 20.0, image_timeout: float = 60.0, verify_below: float = 1.0,
                 color_mode: str = "single"):
        if color_mode not in COLOR_MODES:
            raise ValueError(f"color_mode 는 {COLOR_MODES} 중 하나: {color_mode!r}")
        self.color_mode = color_mode                # single: 추론 1회 · three: 팀원 ask_vlm 세 번
        self.model = model
        self.url = url.rstrip("/").removesuffix("/v1")
        self.text_timeout = text_timeout
        self.image_timeout = image_timeout
        self.verify_below = verify_below            # 1.0 = 항상 VLM 이 손 위를 확인, 0 = 끔
        self._pool = ThreadPoolExecutor(max_workers=1)          # 쥐기 판정 · 문장 이해
        self._color_pool = ThreadPoolExecutor(max_workers=1)    # 쟁반·화면 색 (쥐기 판정과 줄을 나누되, Ollama 는 한 장씩)
        self._no_think = True
        self.online = True                          # 기본은 연결된 것으로 보고, 모니터가 고친다
        self.model_ready = True
        self.status_note = ""
        self._monitor: threading.Thread | None = None
        self.stats = {"interpret_calls": 0, "interpret_changed": 0, "check_calls": 0,
                      "check_agree": 0, "check_disagree": 0, "check_fail": 0}

    # ---- 연결 상태 ----
    def probe(self, timeout: float = 1.5) -> bool:
        """Ollama 가 켜져 있고 모델이 받아져 있는지 확인 (/api/tags)."""
        try:
            with urllib.request.urlopen(f"{self.url}/api/tags", timeout=timeout) as r:
                names = [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
        except Exception as exc:
            self.online, self.model_ready = False, False
            self.status_note = f"Ollama 에 연결할 수 없습니다 ({exc.__class__.__name__})"
            return False
        want = self.model if ":" in self.model else self.model + ":latest"
        self.model_ready = want in names
        self.online = self.model_ready
        self.status_note = "" if self.model_ready else f"모델 {self.model} 이 없습니다 — 'ollama pull {self.model}'"
        return self.online

    def start_monitor(self, every: float = 10.0, on_change=None) -> None:
        def _loop():
            prev = None
            while True:
                now = self.probe()
                if now != prev:
                    if on_change is not None:
                        on_change(now)
                    if now:
                        self.warmup()               # 막 연결됨 → 모델을 미리 올려 둠
                prev = now
                time.sleep(every)
        self._monitor = threading.Thread(target=_loop, daemon=True)
        self._monitor.start()

    def status(self) -> dict:
        return {"online": self.online, "model": self.model, "url": self.url, "note": self.status_note,
                "verify": self.verify_below > 0, "color_mode": self.color_mode}

    # ---- Ollama 호출 ----
    def _chat(self, prompt: str, images: list[str] | None = None, timeout: float = 20.0,
              schema: dict | None = None) -> str:
        msg = {"role": "user", "content": prompt}
        if images:
            msg["images"] = images
        body = {"model": self.model, "stream": False, "messages": [msg], "options": {"temperature": 0}}
        if schema is not None:
            body["format"] = schema                     # 답 형식을 JSON 스키마로 강제 (Ollama structured outputs)
        if self._no_think:
            body["think"] = False                       # 생각 과정을 출력하는 모델이면 끄기
        req = urllib.request.Request(f"{self.url}/api/chat", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())["message"].get("content", "") or ""
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="ignore")
            if self._no_think and "think" in text.lower():   # 생각 기능이 없는 모델(gemma3) → 옵션 빼고 다시
                self._no_think = False
                return self._chat(prompt, images, timeout, schema)
            raise RuntimeError(f"Ollama {e.code}: {text[:120]}")
        except (urllib.error.URLError, OSError):
            self.online = False                         # 다음 모니터 확인까지는 바로 규칙으로
            raise

    def warmup(self) -> None:
        """모델을 메모리에 올려 둔다 (첫 요청이 느리지 않도록). 백그라운드."""
        def _w():
            try:
                self._chat("한 단어로 답해: 준비", timeout=120)
            except Exception:
                pass
        self._pool.submit(_w)

    # ---- 1. 요청 해석 ----
    def interpret(self, text: str) -> tuple[str | None, str, dict]:
        """→ (red/blue/green/None, 작업자에게 보여 줄 답, 정보 {method, reason, seconds})"""
        rule_t, rule_reply = parse_request(text)
        if not _norm(text):
            return None, rule_reply, {"method": "규칙", "reason": "빈 입력", "seconds": 0.0}
        if len(mentioned_colors(text)) > 1:             # "빨간 공이랑 파란 공" — VLM 이 하나를 골라 버리지 않게
            return None, "한 번에 한 가지 색만 말해 주십시오.", {"method": "규칙", "reason": "색이 두 가지 이상", "seconds": 0.0}
        if not mentioned_colors(text) and not has_clue(text):
            return None, ASK_AGAIN, {"method": "규칙", "reason": "색을 짐작할 말이 없음", "seconds": 0.0}
        if not self.online:
            return rule_t, rule_reply, {"method": "단어 규칙 (VLM 꺼짐)", "reason": self.status_note, "seconds": 0.0}

        self.stats["interpret_calls"] += 1
        names = [LABEL_KO[l] for l in SUPPORTED]
        options = "\n".join(f"- {LABEL_KO[l]}: {PART_CUES[l]}" for l in SUPPORTED)
        schema = {"type": "object", "properties": {"part": {"type": "string", "enum": names + ["모름"]},
                                                   "reason": {"type": "string"}}, "required": ["part", "reason"]}
        t0 = time.monotonic()
        try:
            raw = self._chat(INTERPRET_PROMPT.format(options=options, text=text, names=" / ".join(names)),
                             timeout=self.text_timeout, schema=schema)
            d = parse_json(raw)
        except Exception as exc:
            d, raw = {}, f"오류: {exc.__class__.__name__}"
        dt = round(time.monotonic() - t0, 2)
        got = _norm(d.get("part", ""))
        label = next((KO_TO_LABEL[n] for n in names if _norm(n) == got), None) or \
            next((KO_TO_LABEL[n] for n in names if got and _norm(n) in got), None)
        reason = str(d.get("reason", "")) if d else f"VLM 응답 없음 ({raw[:40]})"

        if not d:                                       # VLM 실패 → 단어 규칙
            return rule_t, rule_reply, {"method": "단어 규칙 (VLM 실패)", "reason": reason, "seconds": dt}
        if label is None:
            return None, ASK_AGAIN, {"method": "VLM", "reason": reason, "seconds": dt}
        if label != rule_t:
            self.stats["interpret_changed"] += 1
        return label, f"{LABEL_KO[label]}을 받겠습니다. 로봇 손에 쥐어 주십시오.", \
            {"method": "VLM", "reason": reason, "seconds": dt}

    # ---- 2. 손 위 확인 ----
    def should_check(self, conf: float) -> bool:
        return self.online and self.verify_below > 0 and (self.verify_below >= 1.0 or conf < self.verify_below)

    @staticmethod
    def crop(frame: np.ndarray, box, margin: float = 0.6, side: int = 672) -> np.ndarray | None:
        """탐지 상자(x, y, w, h) 둘레를 넉넉히 잘라 확대"""
        if frame is None or not box:
            return None
        x, y, w, h = box
        cx, cy, half = x + w / 2, y + h / 2, max(w, h) * (0.5 + margin / 2)
        H, W = frame.shape[:2]
        c = frame[int(max(0, cy - half)):int(min(H, cy + half)), int(max(0, cx - half)):int(min(W, cx + half))]
        return cv2.resize(c, (side, side), interpolation=cv2.INTER_CUBIC) if c.size else None

    def ask_team(self, img: np.ndarray, target: str) -> dict:
        """팀원 vlm_go.ask_vlm(사진, 대상, 모델, 주소) 그대로 → {"found": True/False/None, "raw", "seconds", "ok"}
        (Ollama 에 연결하지 못하면 팀원 코드가 sys.exit 를 부르므로 그것만 받아서 '응답 없음' 으로)"""
        self.stats["check_calls"] += 1
        name = LABEL_KO.get(target, target)
        t0 = time.monotonic()
        try:
            found, raw, dt = team_vlm_go().ask_vlm(img, name, self.model, self.url)
            return {"found": bool(found), "raw": str(raw).strip()[:80], "seconds": round(dt, 1), "ok": True}
        except SystemExit as exc:
            self.online = False
            return {"found": None, "raw": str(exc)[:80], "seconds": round(time.monotonic() - t0, 1), "ok": False}
        except Exception as exc:
            return {"found": None, "raw": f"오류: {exc.__class__.__name__}", "seconds": round(time.monotonic() - t0, 1), "ok": False}

    def submit_team(self, img: np.ndarray, target: str) -> Future:
        return self._pool.submit(self.ask_team, img, target)

    def ask_team_color(self, img: np.ndarray) -> dict:
        """팀원 ask_vlm 을 빨간 공·파란 공·초록 공에 한 번씩 불러 색을 고른다.

        한 색만 true → 그 색. 전부 false → 공 없음(label None). 둘 이상 true → ambiguous.
        한 번이라도 응답이 없으면 나머지를 묻지 않고 ok False (그때만 색 규칙으로 대신).
        """
        founds: dict[str, bool] = {}
        seconds = 0.0
        raws: list[str] = []
        for label in SUPPORTED:
            v = self.ask_team(img, label)
            seconds += float(v.get("seconds") or 0)
            raws.append(str(v.get("raw") or ""))
            if v.get("found") is None or not v.get("ok", False):
                return {"label": None, "founds": founds, "ambiguous": False, "ok": False,
                        "raw": (v.get("raw") or "응답 없음")[:80], "seconds": round(seconds, 1)}
            founds[label] = bool(v["found"])
        trues = [lbl for lbl, found in founds.items() if found]
        return {"label": trues[0] if len(trues) == 1 else None, "founds": founds,
                "ambiguous": len(trues) > 1, "ok": True, "raw": " ".join(raws)[:80],
                "seconds": round(seconds, 1)}

    def ask_palm_color(self, img: np.ndarray) -> dict:
        """사진 한 장 → 추론 한 번으로 손 위 공 색. 돌려주는 모양은 ask_team_color 와 같다.

        한 색 → 그 색. "없음" → label None. "모름" → ambiguous (잠시 뒤 다시 물음).
        응답이 없거나 형식이 깨지면 ok False (그때만 색 규칙으로 대신).
        """
        self.stats["check_calls"] += 1
        names = [LABEL_KO[l] for l in SUPPORTED]
        options = "\n".join(f"- {LABEL_KO[l]}: {PART_CUES[l]}" for l in SUPPORTED)
        schema = {"type": "object",
                  "properties": {"ball": {"type": "string", "enum": names + [PALM_NONE, PALM_UNSURE]}},
                  "required": ["ball"]}
        t0 = time.monotonic()
        try:
            h, w = img.shape[:2]
            if max(h, w) > 1024:                          # 팀원 ask_vlm 과 같은 크기 제한
                s = 1024 / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            raw = self._chat(PALM_COLOR_PROMPT.format(options=options, names=" / ".join(names)),
                             [base64.b64encode(buf.tobytes()).decode()], timeout=self.image_timeout, schema=schema)
            ball = str(parse_json(raw).get("ball", ""))
        except Exception as exc:
            raw, ball = f"오류: {exc.__class__.__name__}", ""
        dt = round(time.monotonic() - t0, 1)
        label = palm_label(ball)
        none = {l: False for l in SUPPORTED}
        if label is None:                                 # 형식이 깨짐 · 응답 없음
            return {"label": None, "founds": none, "ambiguous": False, "ok": False,
                    "raw": (raw or "응답 없음")[:80], "seconds": dt}
        if label == PALM_UNSURE:
            return {"label": None, "founds": none, "ambiguous": True, "ok": True, "raw": raw.strip()[:80], "seconds": dt}
        if label == PALM_NONE:
            return {"label": None, "founds": none, "ambiguous": False, "ok": True, "raw": raw.strip()[:80], "seconds": dt}
        return {"label": label, "founds": {l: l == label for l in SUPPORTED}, "ambiguous": False, "ok": True,
                "raw": raw.strip()[:80], "seconds": dt}

    def ask_color(self, img: np.ndarray) -> dict:
        """손 위 공 색. color_mode 에 따라 추론 1회(single) 또는 팀원 ask_vlm 세 번(three)."""
        return self.ask_palm_color(img) if self.color_mode == "single" else self.ask_team_color(img)

    def submit_colors(self, img: np.ndarray) -> Future:
        """쥐기 판정용. 화면을 멈추지 않게 백그라운드에서 손 위 색을 묻는다."""
        return self._pool.submit(self.ask_color, img)

    def submit_colors_bg(self, img: np.ndarray) -> Future:
        """쟁반·화면 표시용. 쥐기 판정 줄과 따로 돈다."""
        return self._color_pool.submit(self.ask_color, img)

    def describe(self, img: np.ndarray) -> dict:
        """사진 → {"fields": {object, color, count, position, state, scene, note}, "seconds", "ok"}"""
        schema = {"type": "object",
                  "properties": {k: ({"type": "integer"} if k == "count" else {"type": "string"}) for k in DESCRIBE_FIELDS},
                  "required": list(DESCRIBE_FIELDS)}
        t0 = time.monotonic()
        try:
            h, w = img.shape[:2]
            if max(h, w) > 1024:
                s = 1024 / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            d = parse_json(self._chat(DESCRIBE_PROMPT, [base64.b64encode(buf.tobytes()).decode()],
                                      timeout=self.image_timeout, schema=schema))
        except Exception:
            d = {}
        fields = {k: str(d.get(k, "")).strip()[:60] for k in DESCRIBE_FIELDS if str(d.get(k, "")).strip()}
        return {"fields": fields, "seconds": round(time.monotonic() - t0, 1), "ok": bool(fields)}

    def submit_describe(self, img: np.ndarray) -> Future:
        return self._pool.submit(self.describe, img)

    def check_part(self, img: np.ndarray) -> dict:
        """(vlm_eval.py 용) 사진 → {"label": red/blue/green/None, "seen", "seconds", "ok"}"""
        self.stats["check_calls"] += 1
        names = [LABEL_KO[l] for l in SUPPORTED]
        options = "\n".join(f"- {LABEL_KO[l]}: {PART_CUES[l]}" for l in SUPPORTED)
        t0 = time.monotonic()
        try:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            raw = self._chat(CHECK_PROMPT.format(options=options, names=" / ".join(names)),
                             [base64.b64encode(buf.tobytes()).decode()], timeout=self.image_timeout)
            d = parse_json(raw)
        except Exception as exc:
            d, raw = {}, f"오류: {exc.__class__.__name__}"
        got = _norm(d.get("name", ""))
        label = next((KO_TO_LABEL[n] for n in names if _norm(n) == got), None)
        return {"label": label, "seen": str(d.get("seen", ""))[:60] if d else raw[:60],
                "seconds": round(time.monotonic() - t0, 1), "ok": bool(d)}

    def submit_check(self, img: np.ndarray) -> Future:
        return self._pool.submit(self.check_part, img)
