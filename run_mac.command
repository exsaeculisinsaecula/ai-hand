#!/bin/bash
# AI-HAND 실행 (macOS) — Finder 에서 두 번 클릭하거나: bash run_mac.command [--mock 등 옵션]
# micro:bit 은 /dev/cu.usbmodem… 으로 자동 탐색, 대시보드 http://127.0.0.1:8090
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "먼저 setup_mac.command 를 실행하십시오"; read -r -p "Enter"; exit 1
fi

# Ollama 앱이 꺼져 있으면 켬 (설치돼 있을 때만)
if [ -d /Applications/Ollama.app ] && ! curl -s -m 1 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  open -a Ollama && sleep 3
fi

echo "처음 실행하면 macOS 가 카메라 · 마이크 권한을 묻습니다 — [허용]을 누르십시오."
echo "  (거절했다면: 시스템 설정 → 개인정보 보호 및 보안 → 카메라 / 마이크 에서 터미널을 켠 뒤 터미널을 ⌘Q 로 끄고 다시 실행)"
echo "시연 중에는 화면이 꺼지거나 잠자기 하지 않습니다. 끝내려면 이 창에서 Ctrl+C."
echo

# caffeinate: 실행하는 동안 디스플레이 · 시스템 잠자기 막음 (덮개를 닫으면 잠듭니다)
exec caffeinate -dims .venv/bin/python handover_app.py "$@"
