"""README 실험 3 — 음성 인식(팀원 vlm_go.Voice: faster-whisper small · CPU int8 · 한국어) 측정.

  python docs/bench/bench_stt.py            # Windows 전용 (한국어 TTS 음성 'Microsoft Heami' 로 녹음 대신 음성 파일을 만듦)

요청 문장을 TTS 로 16 kHz 모노 음성으로 만들고, 백색 잡음을 섞어(깨끗함 · SNR 10 dB · SNR 0 dB)
대시보드와 같은 Voice.listen() (test_file) 으로 글자로 바꾼다.
지표: CER(띄어쓰기 · 문장부호 제외 글자 오류율), 요청 색 정답률(parse_request), 변환 시간.
※ 사람 목소리 · 실제 마이크가 아닌 합성 음성이므로 실제 사용 정확도의 상한에 가깝다.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vision.parts import parse_request  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
SR = 16000
SENTENCES = [
    ("빨간 공 줘", "red"), ("파란 공 줘", "blue"), ("초록 공 줘", "green"),
    ("빨간 공 하나 주세요", "red"), ("파란 공 하나 주세요", "blue"), ("초록 공 하나 주세요", "green"),
    ("빨간 공 가져와", "red"), ("파란 공 가져와", "blue"), ("초록 공 가져와", "green"),
    ("빨강 공 좀 줄래", "red"), ("파랑 공 좀 줄래", "blue"), ("녹색 공 좀 줄래", "green"),
    ("빨간 공 말고 파란 공", "blue"), ("파란 공 말고 초록 공", "green"), ("초록 공 말고 빨간 공", "red"),
]
SNRS = (None, 10, 0)


def tts(text: str, path: Path) -> None:
    ps = ("Add-Type -AssemblyName System.Speech;"
          "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
          "$s.SelectVoice('Microsoft Heami Desktop');"
          "$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
          "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);"
          f"$s.SetOutputToWaveFile('{path}',$f);$s.Speak('{text}');$s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768


def write_wav(path: Path, a: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((np.clip(a, -1, 1) * 32767).astype(np.int16).tobytes())


def add_noise(a: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    p = float(np.mean(a[np.abs(a) > 1e-4] ** 2))
    return a + rng.normal(0, np.sqrt(p / 10 ** (snr_db / 10)), a.shape).astype(np.float32)


def norm(t: str) -> str:
    return re.sub(r"[\s.,!?~·]", "", t)


def cer(ref: str, hyp: str) -> float:
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def main() -> None:
    spec = importlib.util.spec_from_file_location("team_vlm_go", ROOT / "vlm_go" / "vlm_go.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    voice = mod.Voice(4.0, "small")                     # 대시보드(handover_app.py)와 같은 설정
    t0 = time.monotonic()
    if not voice._load():
        sys.exit("faster-whisper 가 설치되지 않았습니다")
    load_s = time.monotonic() - t0
    rng = np.random.default_rng(20261204)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for k, (text, color) in enumerate(SENTENCES):
            clean = Path(td) / f"s{k}.wav"
            tts(text, clean)
            a = read_wav(clean)
            for snr in SNRS:
                p = Path(td) / f"s{k}_{snr}.wav"
                write_wav(p, a if snr is None else add_noise(a, snr, rng))
                voice.test_file = str(p)
                t1 = time.monotonic()
                hyp, _ = voice.listen()
                dt = time.monotonic() - t1
                got, _ = parse_request(hyp)
                rows.append({"ref": text, "hyp": hyp, "snr": snr, "cer": round(cer(text, hyp), 4),
                             "color_ok": got == color, "seconds": round(dt, 3), "audio_s": round(len(a) / SR, 2)})
                print(f"  SNR {str(snr):>4} | {text} → {hyp} | CER {rows[-1]['cer']:.2f} | {dt:.2f}s")
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for snr in SNRS:
        r = [x for x in rows if x["snr"] == snr]
        summary[str(snr)] = {"n": len(r), "cer_mean": round(statistics.mean(x["cer"] for x in r), 4),
                             "color_acc": round(sum(x["color_ok"] for x in r) / len(r), 4),
                             "sec_median": round(statistics.median(x["seconds"] for x in r), 3)}
    env = {"date": time.strftime("%Y-%m-%d"), "model": "faster-whisper small (CPU, int8)",
           "load_s": round(load_s, 2), "tts": "Microsoft Heami Desktop (ko-KR)"}
    (OUT / "stt.json").write_text(json.dumps({"env": env, "summary": summary, "rows": rows}, ensure_ascii=False,
                                             indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
