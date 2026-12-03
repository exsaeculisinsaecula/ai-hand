"""README 그림 만들기: docs/bench/results/*.json → docs/images/fig_*.png

  python docs/bench/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
IMG = HERE.parents[0] / "images"

# 색: 공 색은 그 공을 뜻함 (빨강 · 파랑 · 초록), 비교 두 계열은 파랑 · 주황. 글자는 글자색만 씀.
RED, BLUE, GREEN, ORANGE = "#ec4647", "#257de0", "#008a17", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def setup_font() -> None:
    for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({"axes.unicode_minus": False, "font.size": 10, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def save(fig, name: str) -> None:
    IMG.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMG / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  →", IMG / name)


def fig_confusion(vlm: dict) -> None:
    rows = vlm["color"]["rows"]
    truths = ["red", "blue", "green", "empty"]
    preds = ["red", "blue", "green", "empty", "ambiguous", "no_answer"]
    tko = {"red": "빨간 공", "blue": "파란 공", "green": "초록 공", "empty": "빈 손"}
    pko = {**tko, "ambiguous": "애매(2색↑)", "no_answer": "응답 없음"}
    m = [[sum(1 for r in rows if r["truth"] == t and r["pred"] == p) for p in preds] for t in truths]
    n = vlm["color"]["n_per_class"]
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    ax.imshow(m, cmap=cmap, vmin=0, vmax=n, aspect="auto")
    for i, row in enumerate(m):
        for j, v in enumerate(row):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > n * 0.55 else INK, fontsize=11)
    ax.set_xticks(range(len(preds)), [pko[p] for p in preds])
    ax.set_yticks(range(len(truths)), [tko[t] for t in truths])
    ax.set_xlabel("VLM 판정 (세 색 질의 결과)")
    ax.set_ylabel("실제 (합성 사진)", labelpad=12)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    acc = sum(m[i][i] for i in range(4)) / sum(map(sum, m))
    ax.set_title(f"그림 5. 손 위 공 색 판정 혼동 행렬 — 정확도 {acc:.0%} (n={sum(map(sum, m))})", loc="left", color=INK)
    save(fig, "fig_vlm_confusion.png")


def fig_latency(vlm: dict) -> None:
    cold = vlm["latency"]["cold_s"]
    warm = vlm["latency"]["warm_s"]
    dec = [r["seconds"] for r in vlm["color"]["rows"]]
    groups = [("모델을 내린 뒤 첫 질의\n(콜드 스타트)", cold), ("같은 사진 재질의\n(캐시 적중)", warm),
              ("새 사진 색 판정 1건\n(질의 3회)", dec)]
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for i, (name, xs) in enumerate(groups):
        y = [i + ((k % 7) - 3) * 0.035 for k in range(len(xs))]
        ax.scatter(xs, y, s=22, color=BLUE, alpha=0.55, edgecolors="white", linewidths=0.8, zorder=3)
        med = statistics.median(xs)
        ax.plot([med, med], [i - 0.25, i + 0.25], color=INK, lw=2, zorder=4)
        ax.text(med * 1.06, i - 0.3, f"중앙값 {med:.2f} s", ha="left", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(groups)), [g[0] for g in groups])
    ax.set_ylim(-0.5, len(groups) - 0.3)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1, 2, 5]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlim(0.1, 6.5)
    ax.set_xlabel("걸린 시간 (초, 로그 눈금)")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    ax.set_title("그림 6. VLM 응답 시간 (Gemma 3 4B · Ollama · RTX 4060)", loc="left", color=INK)
    save(fig, "fig_vlm_latency.png")


def fig_request(vlm: dict) -> None:
    rows = vlm["request"]["rows"]
    kinds = list(dict.fromkeys(r["kind"] for r in rows))
    rule = [sum(r["rule"] == r["answer"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows) for k in kinds]
    vlmv = [sum(r["vlm"] == r["answer"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows) for k in kinds]
    cnt = [sum(r["kind"] == k for r in rows) for k in kinds]
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    w = 0.36
    xs = range(len(kinds))
    ax.bar([x - w / 2 - 0.01 for x in xs], [v * 100 for v in rule], w, color=ORANGE, label="단어 규칙만")
    ax.bar([x + w / 2 + 0.01 for x in xs], [v * 100 for v in vlmv], w, color=BLUE, label="규칙 + VLM")
    for x, a, b in zip(xs, rule, vlmv):            # 100 % 가 아닌 막대만 숫자를 붙임 (나머지는 눈금으로 읽힘)
        if a < 1:
            ax.text(x - w / 2, a * 100 + 2, f"{a:.0%}", ha="center", fontsize=8.5, color=INK)
        if b < 1:
            ax.text(x + w / 2, b * 100 + 2, f"{b:.0%}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(list(xs), [f"{k}\n(n={c})" for k, c in zip(kinds, cnt)])
    ax.set_ylim(0, 115)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("정답률 (%)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.13), ncol=2)
    n = len(rows)
    tr, tv = sum(r["rule"] == r["answer"] for r in rows), sum(r["vlm"] == r["answer"] for r in rows)
    ax.set_title(f"그림 7. 요청 문장 해석 정답률 — 규칙 {tr}/{n}, 규칙+VLM {tv}/{n}", loc="left", color=INK, pad=24)
    save(fig, "fig_request.png")


def fig_stt(stt: dict) -> None:
    s = stt["summary"]
    keys = list(s.keys())
    label = {"None": "깨끗함", "10": "SNR 10 dB", "0": "SNR 0 dB"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.6, 2.7))
    cer = [s[k]["cer_mean"] * 100 for k in keys]
    acc = [s[k]["color_acc"] * 100 for k in keys]
    for ax, vals, title, fmt in ((a1, cer, "글자 오류율 CER (%) ↓", "{:.1f}%"), (a2, acc, "요청 색 정답률 (%) ↑", "{:.0f}%")):
        ax.bar(range(len(keys)), vals, 0.55, color=BLUE)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals + [1]) * 0.03, fmt.format(v), ha="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(keys)), [label.get(k, k) for k in keys])
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(vals + [1]) * 1.2 if ax is a1 else 112)
    fig.suptitle(f"그림 8. 음성 인식 (Whisper small · CPU int8) — 문장 {s[keys[0]]['n']}개 × 잡음 3단계",
                 x=0.01, ha="left", color=INK, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_stt.png")


def fig_timeline(vlm: dict, stt: dict | None) -> None:
    """한 번의 전달 주기 시간 구성 (펌웨어 동작 시간 + 측정한 VLM 시간). 사람이 공을 올리는 시간은 제외."""
    dec = statistics.median(r["seconds"] for r in vlm["color"]["rows"])
    one = dec / 3                                   # 새 사진 질의 1회
    req = [r["seconds"] for r in vlm["request"]["rows"] if r["method"] == "VLM"]
    req_s = statistics.median(req) if req else 0.5
    steps = [("요청 해석 (VLM)", req_s, BLUE), ("OPEN 손 펴기", 0.78, INK2),
             ("놓임 감지 (6프레임 정지)", 0.30, INK2), ("색 판정 (VLM 3회)", dec, BLUE),
             ("GRIP 쥐기", 1.58, INK2), ("PLACE 회전·펴기·복귀", 1.58 + 0.78 + 0.3 + 1.58, INK2),
             ("손 빔 확인 (대기 1.5 s + VLM 1회)", 1.5 + one, BLUE)]
    if stt:
        steps.insert(0, ("음성 녹음 4 s + 변환", 4.0 + stt["summary"]["None"]["sec_median"], ORANGE))
    fig, ax = plt.subplots(figsize=(6.6, 0.42 * len(steps) + 0.9))
    t = 0.0
    for i, (name, d, c) in enumerate(steps):
        ax.barh(i, d, left=t, height=0.6, color=c)
        ax.text(t + d + 0.08, i, f"{d:.2f} s", va="center", fontsize=8.5, color=INK)
        t += d
    ax.set_yticks(range(len(steps)), [s[0] for s in steps])
    ax.invert_yaxis()
    ax.set_xlabel("누적 시간 (초) — 사람이 공을 올리는 시간 제외")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, t * 1.12)
    ax.set_title(f"그림 4. 전달 1회의 시간 구성 (기계 쪽 합계 약 {t:.1f} s)", loc="left", color=INK)
    save(fig, "fig_timeline.png")


def main() -> None:
    setup_font()
    vlm = json.loads((RES / "vlm.json").read_text(encoding="utf-8"))
    stt_p = RES / "stt.json"
    stt = json.loads(stt_p.read_text(encoding="utf-8")) if stt_p.exists() else None
    fig_confusion(vlm)
    fig_latency(vlm)
    fig_request(vlm)
    fig_timeline(vlm, stt)
    if stt:
        fig_stt(stt)


if __name__ == "__main__":
    main()
