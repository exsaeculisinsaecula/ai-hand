"""README 실험 1 · 2 — VLM(Gemma 3 4B, Ollama) 측정.

  python docs/bench/bench_vlm.py                     # 추론 1회(기본) → docs/bench/results/vlm_single.json
  python docs/bench/bench_vlm.py --vlm-color three   # 예전 방식(세 번) → docs/bench/results/vlm.json

실험 1. 손 위 공 색 판정 (대시보드와 같은 경로: VlmBridge.ask_color
        → single: 추론 1회 · three: 팀원 vlm_go.ask_vlm 세 번)
        합성 손바닥 사진 4종(빨강 · 파랑 · 초록 · 빈 손) × N장. 실제 공 사진이 아님에 주의.
실험 2. 요청 문장 해석: 단어 규칙(parse_request)만 vs 규칙 + VLM(VlmBridge.interpret)
        문장 목록: docs/bench/request_cases_color.csv
그 밖에: 모델을 메모리에서 내린 뒤 첫 호출 시간(콜드 스타트)과 이어진 호출 시간(웜)을 잰다.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import platform
import random
import statistics
import sys
import time
import urllib.request

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vision.parts import LABEL_KO, parse_request  # noqa: E402
from vision.vlm_bridge import VlmBridge  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SAMPLES = HERE / "samples"
MODEL = "gemma3:4b"
URL = "http://127.0.0.1:11434"
N_PER_CLASS = 10
CLASSES = ("red", "blue", "green", "empty")
BALL_BGR = {"red": (40, 40, 200), "blue": (190, 90, 30), "green": (60, 160, 40)}
BACKGROUNDS = [(205, 205, 205), (170, 190, 215), (120, 120, 125), (230, 225, 215), (90, 100, 110)]


def synth_palm(cls: str, rng: random.Random) -> np.ndarray:
    """손바닥 영역을 흉내 낸 사진: 배경 + 손가락 모양 막대 + (공: 음영 있는 원).
    대시보드가 VLM 에 보내는 손 영역 사진과 비슷한 크기(약 600×470)."""
    h, w = 470, 600
    bg = np.array(rng.choice(BACKGROUNDS), np.float32)
    img = np.ones((h, w, 3), np.float32) * bg
    img += np.random.default_rng(rng.randint(0, 10**6)).normal(0, 6, img.shape)      # 센서 잡음
    hand = np.array((215, 220, 225), np.float32) * rng.uniform(0.85, 1.0)           # 흰 플라스틱 손
    cv2.rectangle(img, (110, 170), (490, 470), hand.tolist(), -1)                     # 손바닥
    for k in range(4):                                                               # 손가락
        x = 125 + k * 92
        cv2.rectangle(img, (x, 20 + rng.randint(0, 40)), (x + 70, 180), (hand * 0.97).tolist(), -1)
    cv2.rectangle(img, (40, 260), (115, 330), (hand * 0.95).tolist(), -1)            # 엄지
    if cls in BALL_BGR:
        r = rng.randint(45, 75)
        cx, cy = rng.randint(200, 400), rng.randint(250, 380)
        base = np.array(BALL_BGR[cls], np.float32) * rng.uniform(0.8, 1.15)
        yy, xx = np.mgrid[0:h, 0:w]
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        inside = d <= r
        hl = np.sqrt((xx - cx + r * 0.35) ** 2 + (yy - cy + r * 0.35) ** 2) / r      # 왼쪽 위 빛
        shade = np.clip(1.25 - 0.55 * hl, 0.45, 1.25)[..., None]
        ball = np.clip(base * shade, 0, 255)
        shadow = (np.sqrt((xx - cx - 10) ** 2 + (yy - cy - r * 0.9) ** 2) <= r * 0.8) & ~inside
        img[shadow] *= 0.8
        img[inside] = ball[inside]
    img = cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (3, 3), 0)
    return img


def unload() -> None:
    body = json.dumps({"model": MODEL, "keep_alive": 0}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(f"{URL}/api/generate", body,
                                                      {"Content-Type": "application/json"}), timeout=30).read()
    except Exception:
        pass
    time.sleep(2.0)


def ollama_version() -> str:
    try:
        return json.loads(urllib.request.urlopen(f"{URL}/api/version", timeout=3).read())["version"]
    except Exception:
        return "?"


def exp_color(b: VlmBridge) -> dict:
    rng = random.Random(20261204)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    rows = []
    for cls in CLASSES:
        for i in range(N_PER_CLASS):
            img = synth_palm(cls, rng)
            if i == 0:
                cv2.imwrite(str(SAMPLES / f"synth_{cls}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            t0 = time.monotonic()
            v = b.ask_color(img)
            wall = time.monotonic() - t0
            if not v["ok"]:
                pred = "no_answer"
            elif v["ambiguous"]:
                pred = "ambiguous"
            else:
                pred = v["label"] or "empty"
            rows.append({"truth": cls, "pred": pred, "founds": v["founds"], "seconds": round(wall, 3)})
            print(f"  {cls:<6} → {pred:<9} {wall:.2f}s {v['founds']}")
    return {"n_per_class": N_PER_CLASS, "rows": rows}


def exp_request(b: VlmBridge) -> dict:
    cases = list(csv.DictReader(open(HERE / "request_cases_color.csv", encoding="utf-8-sig")))
    to_label = {v: k for k, v in LABEL_KO.items() if k in ("red", "blue", "green")}
    rows = []
    for c in cases:
        ans = to_label.get(c["answer"].strip())           # None = 모름이 정답
        rule, _ = parse_request(c["request"])
        vt, _, info = b.interpret(c["request"])
        rows.append({"request": c["request"], "kind": c["kind"], "answer": ans, "rule": rule, "vlm": vt,
                     "method": info.get("method"), "seconds": info.get("seconds", 0.0)})
        print(f"  {c['request']:<22} 정답 {ans} | 규칙 {rule} | +VLM {vt} ({info.get('method')} {info.get('seconds')}s)")
    return {"rows": rows}


def exp_latency(b: VlmBridge) -> dict:
    rng = random.Random(7)
    img = synth_palm("red", rng)
    cold = []
    for _ in range(3):
        unload()
        t0 = time.monotonic()
        b.ask_color(img)
        cold.append(round(time.monotonic() - t0, 3))
    warm = []
    for _ in range(20):
        t0 = time.monotonic()
        b.ask_color(img)
        warm.append(round(time.monotonic() - t0, 3))
    print(f"  cold {cold} · warm median {statistics.median(warm):.3f}s")
    return {"cold_s": cold, "warm_s": warm}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-color", choices=("single", "three"), default="single")
    mode = ap.parse_args().vlm_color
    b = VlmBridge(MODEL, URL, color_mode=mode)
    out_file = OUT / ("vlm.json" if mode == "three" else "vlm_single.json")
    if not b.probe():
        sys.exit(f"Ollama/{MODEL} 없음: {b.status_note}")
    env = {"date": time.strftime("%Y-%m-%d"), "model": MODEL, "color_mode": mode, "ollama": ollama_version(),
           "os": platform.platform(), "python": platform.python_version(), "cpu": platform.processor()}
    print("[지연 시간]")
    lat = exp_latency(b)
    print("[실험 1] 손 위 공 색")
    color = exp_color(b)
    print("[실험 2] 요청 해석")
    req = exp_request(b)
    out_file.write_text(json.dumps({"env": env, "latency": lat, "color": color, "request": req},
                                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out_file}")


if __name__ == "__main__":
    main()
