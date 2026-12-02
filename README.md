# 공 전달 로봇 (서 있는 AiHand + micro:bit + USB 웹캠)

작업자가 "빨간 공 줘"처럼 요청하면 로봇 손이 펴서 기다리고, 손에 올린 공의 색을 확인해 맞으면 쥐고 → 손목을 돌려 내려놓고 → 정면으로 돌아옵니다.

| 파일 | 하는 일 |
|---|---|
| `handover_app.py` | 서버: 카메라 · 인식 · 로봇 연결 · 대시보드 (`http://127.0.0.1:8090`) |
| `index.html` | 대시보드 화면 (3D 손 그림은 `sim/wireframe_3d.js` · `sim/simulation_engine.js`) |
| `controller/handover.py` | 받기 작업 단계 (대기 → 요청 → 받기 → 확인 → 잡기 → 내려놓기 → 복귀) |
| `controller/estop.py` | 비상정지 버튼 감시 · 정지 잠금 · 스위치 등록 |
| `vision/parts.py` · `vision/vlm_bridge.py` | 공 색 규칙 · VLM(Ollama) 연결 |
| `vlm_go/` | 팀원 VLM · 음성 · micro:bit 펌웨어(`microbit_go.py`) — 고치지 않고 그대로 씀 |
| `vlm_eval.py` | VLM 효과 측정 (발표용) |

## 실행
> **받을 물건: 빨간 공 · 파란 공 · 초록 공.** 검색창 문장 이해와 손 위 공 확인은 VLM(로컬 Ollama · Gemma 3 4B, 팀 vlm-go 방식)이 맡고,
> Ollama 가 꺼져 있으면 단어 규칙·색 규칙으로 동작합니다.
> 요청은 글자 또는 **음성**(입력창 [말하기], 팀원 `vlm_go/` 의 Whisper)으로 할 수 있습니다. 팀원의 단독 시험 도구는 `vlm_go/README.md`.
> 이어서 작업하는 분은 먼저 [`docs/HANDOFF.md`](docs/HANDOFF.md) 를 읽어 주십시오.

로봇손은 팔 없이 서 있고, 사람이 손바닥에 공을 쥐어 줍니다. 작업자가 대시보드에 "빨간 공 줘"처럼 입력하면
손을 펴고 기다리다가, 손 영역에 놓인 공의 색을 확인해 맞으면 쥐고 → 손목을 돌려 내려놓고 → 정면으로 돌아온 뒤 손이 비었는지 카메라로 확인합니다.
다른 색 공이면 손목을 좌우로 흔들어(NG) 알려 주고, 그 공을 치울 때까지 다시 판정하지 않습니다.

```bash
python3 -m venv .venv
.venv/bin/pip install pyserial "numpy<2" "opencv-python-headless==4.10.0.84"
.venv/bin/pip install "torch==2.2.2" "torchvision==0.17.2" ultralytics     # Intel Mac 은 torch 2.2.2 가 마지막
.venv/bin/python handover_app.py            # micro:bit 자동 탐색 · 펌웨어 자동 설치 · USB 웹캠 1번
.venv/bin/python handover_app.py --mock     # 로봇 없이 화면 흐름 시험
# 옵션: --camera 1  --vlm  --port /dev/cu.usbmodemXXXX   (--model 은 red/blue/green 클래스 YOLO 가 생겼을 때만)
```

**Windows**: `setup_windows.bat`(처음 한 번) → `run_windows.bat`. micro:bit 는 COM 포트를 자동으로 찾고(직접 지정: `run_windows.bat --port COM5`),
카메라는 대시보드 카메라 칸의 [+ 카메라 추가]에서 미리보기를 보고 고릅니다.
대시보드는 휴대폰·태블릿·노트북 화면 크기에 맞춰 배치가 바뀝니다.

**macOS (시연용 MacBook Air 15, Apple Silicon)**: `setup_mac.command`(처음 한 번, Python 3.10 이상 필요 — 맥 기본 3.9 는 안 됨) → `run_mac.command`.
Finder 에서 두 번 클릭하거나 터미널에서 `bash run_mac.command`(옵션도 그대로: `bash run_mac.command --mock`).
- 처음 실행할 때 카메라 · 마이크 권한 창에서 [허용]. 거절했다면 시스템 설정 → 개인정보 보호 및 보안 → 카메라/마이크에서 터미널을 켜고 터미널을 ⌘Q 로 끈 뒤 다시 실행.
- 실행하는 동안 `caffeinate` 로 화면 꺼짐 · 잠자기를 막습니다 (덮개를 닫으면 잠듭니다). Ollama 앱이 설치돼 있으면 꺼져 있을 때 자동으로 켭니다.
- micro:bit · USB 웹캠은 USB-C 허브/어댑터로 연결합니다. 근처 iPhone 이 연속성 카메라로 잡히면 카메라 순서가 바뀔 수 있으니 [+ 카메라 추가] 미리보기로 확인하십시오.
- 화면은 기본 해상도(1440×932 pt)의 Chrome · Safari 창에 스크롤 없이 맞습니다. 전체 화면(⌃⌘F)이면 카메라 영상이 더 커집니다.

| 항목 | 값 |
|---|---|
| 인식 | VLM (Gemma 3 4B): 손 위 사진 + 대상 → found true/false. Ollama 가 꺼져 있으면 색 규칙 (`docs/HANDOFF.md`) |
| 쥐는 조건 | 손 영역 안 탐지 신뢰도 ≥ 0.45, 같은 자리에서 연속 6회(약 1초), 손 영역 움직임 없음(사람 손이 빠짐) |
| 동작 | 쥐기 엄지 130°·손가락 50° 1.5초 / 펴기 0.7초 (팀 보정값) / 손목 내려놓기 180°(최대) → 정면 90°, 회전 1.5초 (코사인 이징) |
| 전달 확인 | 내려놓은 뒤 1.5초 동안 손 영역이 비어야 "완료", 공이 남아 있으면 "실패"로 기록 |
| 정지 | 대시보드 버튼 / Space / micro:bit A+B. 펌웨어가 이동 중 단계마다 STOP 을 확인해 중단 |
| 연결 | micro:bit 자동 탐색·재연결, 2초 PING, 펌웨어 버전(`VER`) 확인 후 자동 설치 |

- 서보 전원 어댑터를 켜야 움직입니다. micro:bit 방향(앞뒤)을 꼭 확인하십시오.
- 손 영역(공을 올려 놓을 자리)은 `data/palm_roi.json` 에 저장된 값을 씁니다 (없으면 화면 가운데 기본값).
- 내려놓기 각도는 [로그 · 설정] → 시스템 탭에서 바꿉니다 (`data/handover_settings.json`).

## 테스트 실행
```powershell
python -m unittest discover -s tests -v
```
