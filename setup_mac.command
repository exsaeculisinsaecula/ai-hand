#!/bin/bash
# AI-HAND macOS 설치 (처음 한 번) — Finder 에서 두 번 클릭하거나: bash setup_mac.command
cd "$(dirname "$0")" || exit 1

# Python 3.10 이상 찾기 (맥 기본 python3 는 3.9 라서 쓰지 않음). 시험한 3.12 를 먼저, 없으면 더 새 버전도 씀
PY=""
for c in python3.12 python3.11 python3.10 python3.13 python3.14 /opt/homebrew/bin/python3 /usr/local/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  echo "[오류] Python 3.10 이상이 없습니다."
  echo "  https://www.python.org/downloads/macos/ 에서 설치하거나 'brew install python@3.12' 를 실행한 뒤 다시 실행하십시오."
  read -r -p "Enter 를 누르면 닫힙니다"; exit 1
fi
echo "Python: $("$PY" --version)  ($PY)"

"$PY" -m venv .venv || { echo "[오류] 가상환경을 만들지 못했습니다"; read -r -p "Enter"; exit 1; }
.venv/bin/python -m pip install --upgrade pip
# numpy<2 는 Python 3.12 까지만 (3.13 이상에는 numpy 1.x 설치 파일이 없음)
.venv/bin/python -m pip install pyserial "numpy<2; python_version<'3.13'" "numpy; python_version>='3.13'" "opencv-python-headless==4.10.0.84" ultralytics \
  || { echo "[오류] 패키지 설치 실패 (인터넷 연결 확인)"; read -r -p "Enter"; exit 1; }
# 음성 입력 (없어도 글자 입력은 됨)
if .venv/bin/python -m pip install -r vlm_go/requirements-voice.txt; then
  # Whisper small 모델(약 0.5GB)을 지금 받아 둠 — 시연장에 인터넷이 없어도 [말하기] 가 되게
  echo "음성 인식 모델(Whisper small)을 내려받습니다 (처음 한 번)"
  .venv/bin/python -c "from faster_whisper import WhisperModel; WhisperModel('small', device='cpu', compute_type='int8')" \
    && echo "음성 인식 모델 준비 완료" \
    || echo "[주의] 음성 인식 모델을 미리 받지 못했습니다 — 처음 [말하기] 를 쓸 때 인터넷이 필요합니다"
else
  echo "[주의] 음성 입력 패키지 설치 실패 — 글자 입력만 쓸 수 있습니다"
fi

chmod +x run_mac.command 2>/dev/null

echo
if command -v ollama >/dev/null 2>&1; then
  echo "Ollama 확인됨 — VLM 모델을 내려받습니다 (처음 한 번, 약 3GB)"
  ollama pull gemma3:4b || echo "[주의] 모델을 받지 못했습니다. Ollama 앱을 켠 뒤 'ollama pull gemma3:4b' 를 실행하십시오."
else
  echo "[참고] VLM(문장 이해 · 공 색 확인)을 쓰려면 https://ollama.com/download 에서 Ollama 를 설치하고"
  echo "       'ollama pull gemma3:4b' 를 실행하십시오. 없으면 단어 규칙 · 색 규칙으로 동작합니다."
fi
echo
echo "설치 완료. run_mac.command 를 실행하십시오."
read -r -p "Enter 를 누르면 닫힙니다"
