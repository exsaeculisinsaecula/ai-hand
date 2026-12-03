# AI-HAND · 공 전달 로봇

작업자가 **"빨간 공 줘"** 라고 말하거나 입력하면, 로봇 손이 손을 펴고 기다립니다.
손바닥에 공을 올리면 카메라와 VLM 이 **요청한 색의 공인지** 확인하고,
맞으면 **쥐고 → 손목을 돌려 내려놓고 → 정면으로 돌아옵니다.** 다른 색이면 손목을 흔들어(NG) 알려 줍니다.

![대시보드 — 대기 화면](docs/images/dashboard_idle.png)

---

## 목차
1. [동작 흐름](#1-동작-흐름)
2. [시스템 구조도](#2-시스템-구조도)
3. [대시보드 화면](#3-대시보드-화면)
4. [준비물](#4-준비물)
5. [설치와 실행](#5-설치와-실행)
6. [사용 방법](#6-사용-방법)
7. [비상정지](#7-비상정지)
8. [폴더 구조](#8-폴더-구조)
9. [실행 옵션](#9-실행-옵션)
10. [문제 해결](#10-문제-해결)
11. [테스트](#11-테스트)

---

## 1. 동작 흐름

```mermaid
flowchart LR
    A(["대기"]) -->|"요청: 빨간 공 줘 (글자 · 음성)"| B["요청<br/>손 펴기"]
    B --> C["받기<br/>손바닥에 공을 기다림"]
    C -->|"공이 놓이고 1초 정지"| D{"확인<br/>VLM: 요청한 색인가?"}
    D -->|"맞음"| E["잡기<br/>GRIP"]
    D -->|"다른 색"| F["NG<br/>손목 흔들기"]
    F -->|"공을 치우면"| C
    E --> G["내려놓기<br/>손목 180°"]
    G --> H["복귀<br/>정면 90°"]
    H -->|"손이 비었는지 확인"| A
```

| 단계 | 하는 일 | 판단하는 것 |
|---|---|---|
| 요청 | 문장을 이해해 빨강 · 파랑 · 초록 중 하나로 정하고 손을 폅니다 | VLM (Ollama 가 꺼져 있으면 단어 규칙) |
| 받기 | 손 영역(카메라 가운데 사각형)에 무언가 놓였는지 봅니다 | 화면 변화 감지 (색과 무관) |
| 확인 | 손 위 사진을 보고 요청한 공인지 판단합니다 | 팀원 `vlm_go` 의 `ask_vlm` (Gemma 3 4B) |
| 잡기 · 내려놓기 · 복귀 | micro:bit 에 `GRIP` → `PLACE` → `HOME` 명령을 보냅니다 | — |
| 마무리 | 내려놓은 뒤 손이 비었는지 다시 확인합니다 | VLM |

---

## 2. 시스템 구조도

### 하드웨어 연결

```mermaid
flowchart LR
    subgraph PC["노트북 (Windows / macOS)"]
        APP["handover_app.py<br/>서버 · 인식 · 로봇 제어"]
        WEB["대시보드<br/>http://127.0.0.1:8090"]
        OLL["Ollama<br/>Gemma 3 4B (VLM)"]
    end
    MIC["마이크<br/>(음성 요청)"] --> APP
    CAM["USB 웹캠<br/>손바닥을 비춤"] -->|"영상"| APP
    APP <-->|"USB 시리얼<br/>OPEN · GRIP · PLACE · NG · HOME · STOP"| MB["micro:bit<br/>펌웨어 microbit_go.py"]
    MB -->|"서보 신호"| HAND["로봇 손<br/>손가락 서보 + 손목 서보"]
    PWR["서보 전원 어댑터"] --> ES1["비상정지 버튼<br/>NC 접점 ①"] --> HAND
    ES2["비상정지 버튼<br/>NC 접점 ②"] <-->|"감시 신호"| USBS["USB-시리얼 어댑터<br/>(CH340 · CP2102 등)"] --> APP
    APP <--> WEB
    APP <-->|"사진 + 질문"| OLL
```

### 소프트웨어 구성

```mermaid
flowchart TB
    UI["index.html<br/>대시보드 화면 · 3D 손 (sim/)"]
    SRV["handover_app.py<br/>HTTP 서버 · 카메라 · RobotLink"]
    TASK["controller/handover.py<br/>받기 작업 단계 관리"]
    EST["controller/estop.py<br/>비상정지 감시 · 명령 차단"]
    VIS["vision/parts.py<br/>공 · 화면 변화 감지 (색 규칙)"]
    VLM["vision/vlm_bridge.py<br/>VLM 연결 (문장 이해 · 공 확인)"]
    TEAM["vlm_go/<br/>팀원 코드 그대로<br/>ask_vlm · 음성(Whisper) · 펌웨어"]

    UI <-->|"/api/state · /api/action · /api/video"| SRV
    SRV --> TASK
    SRV --> VIS
    SRV --> VLM
    VLM --> TEAM
    TASK -->|"로봇 명령"| EST
    EST -->|"허용된 명령만"| MBX[("micro:bit")]
```

---

## 3. 대시보드 화면

브라우저에서 `http://127.0.0.1:8090` 이 자동으로 열립니다.

| 대기 | 공을 기다리는 중 (빨간 공 요청 후) |
|---|---|
| ![대기](docs/images/dashboard_idle.png) | ![받기](docs/images/dashboard_receive.png) |

> 위 사진은 로봇 · 카메라 없이 모의 모드(`--mock`)로 찍은 화면입니다. 실제로는 카메라 칸에 손바닥 영상과 공 표시가 나옵니다.
> 시연용 MacBook Air 15 의 전체 화면(브라우저 1440×900, `F` 키)에 맞춘 배치입니다. 창 모드나 다른 해상도에서는 카메라 칸이 영상 비율(16:9)을 지키며 크기가 바뀌고, 남는 높이는 요청 칸(입력 · 버튼 · VLM 답)이 씁니다.

| 위치 | 내용 |
|---|---|
| 맨 위 줄 | 완료 횟수 · 성공률 · 평균 시간, 로봇(micro:bit) · 카메라 · 비상정지 연결 상태, [전체 화면], [로그 · 설정] |
| 왼쪽 **현재 상태** | 단계 막대(대기 → 요청 → 받기 → 확인 → 잡기 → 내려놓기 → 복귀), 3D 손 모습, 공을 올릴 자리 안내 |
| 왼쪽 가운데 | **[비상 정지]** 버튼, 신호등(정지 · 정상), **[리셋]** |
| 오른쪽 **카메라** | 손바닥 영상, 공 위치 표시. [+ 카메라 추가] 에서 미리보기를 보고 카메라를 고릅니다 |
| 오른쪽 아래 | 요청 입력창, **[말하기]**(음성), **[가져오기]**, 빠른 버튼(빨간 · 파란 · 초록 공 줘) |
| 왼쪽 아래 **연결** | 음성 · CAM 1 · PC · VLM · 로봇 손 · 비상정지 연결 그림 (빨간 점선 = 끊김) |

---

## 4. 준비물

| 구분 | 내용 |
|---|---|
| 컴퓨터 | Windows 10/11 또는 macOS (Apple Silicon 권장), **Python 3.10 이상** |
| 로봇 | 로봇 손 + micro:bit (USB 케이블), 서보 전원 어댑터 |
| 카메라 | USB 웹캠 1대 — 로봇 손바닥이 화면 가운데에 오도록 고정 |
| VLM (권장) | [Ollama](https://ollama.com/download) + `gemma3:4b` 모델 (약 3GB). 없으면 단어 규칙 · 색 규칙으로 동작 |
| 공 | 빨간 공 · 파란 공 · 초록 공 |
| 비상정지 (선택) | NC 접점 2개짜리 버튼 + USB-시리얼 어댑터 ([7. 비상정지](#7-비상정지)) |

---

## 5. 설치와 실행

### 5-1. 코드 받기

```bash
git clone https://github.com/exsaeculisinsaecula/ai-hand.git
cd ai-hand
```
또는 GitHub 페이지의 **Code → Download ZIP** 으로 받아 압축을 풉니다.

### 5-2. Windows

| 순서 | 할 일 |
|---|---|
| 1 | [python.org](https://www.python.org/downloads/) 에서 Python 3.10 이상 설치 (설치 화면에서 **Add python.exe to PATH** 체크) |
| 2 | `setup_windows.bat` 두 번 클릭 — 처음 한 번만 (`.venv` 를 만들고 패키지 설치) |
| 3 | (VLM) 명령창에서 `winget install Ollama.Ollama` → `ollama pull gemma3:4b` |
| 4 | (음성) `.venv\Scripts\python.exe -m pip install -r vlm_go\requirements-voice.txt` |
| 5 | micro:bit · 웹캠을 꽂고 **`run_windows.bat`** 두 번 클릭 → 대시보드가 열립니다 |

### 5-3. macOS

| 순서 | 할 일 |
|---|---|
| 1 | Python 3.10 이상 설치 (맥 기본 3.9 는 안 됩니다): [python.org](https://www.python.org/downloads/macos/) 또는 `brew install python@3.12` |
| 2 | (VLM) [Ollama](https://ollama.com/download) 앱 설치 |
| 3 | `setup_mac.command` 두 번 클릭 — 처음 한 번만 (패키지 · 음성 · `gemma3:4b` 까지 설치) |
| 4 | micro:bit · 웹캠을 꽂고 **`run_mac.command`** 두 번 클릭 |
| 5 | 처음 실행할 때 카메라 · 마이크 권한 창에서 **[허용]** |

> **시연 전에 미리 설치하십시오.** `setup_mac.command` 는 VLM(약 3.3GB) · 음성 인식 모델(약 0.5GB) · 패키지(약 1GB)를 내려받습니다.
> 휴대폰 핫스팟이면 데이터가 많이 들고 오래 걸리니 Wi-Fi 에서 한 번 해 두는 것이 좋습니다. **설치가 끝나면 실행 중에는 인터넷이 없어도 됩니다** (VLM · 음성 인식 모두 맥북 안에서 동작).
> 대시보드는 Safari · Chrome 모두 됩니다. 카메라 · 마이크는 브라우저가 아니라 프로그램이 직접 쓰므로, 권한은 처음 실행할 때 **터미널**에 한 번만 허용하면 됩니다.
> 두 번 클릭이 막히면 터미널에서 `bash setup_mac.command` / `bash run_mac.command` 로 실행하십시오.
> 실행하는 동안 화면이 꺼지거나 잠자기 하지 않습니다(덮개를 닫으면 잠듭니다). 끝내려면 터미널 창에서 `Ctrl+C`.

### 5-4. 로봇 없이 화면만 보기

```bash
run_windows.bat --mock          # Windows
bash run_mac.command --mock     # macOS
```

### 5-5. 자동으로 되는 것
- **micro:bit**: 포트를 자동으로 찾고, 펌웨어 버전이 다르면 `vlm_go/microbit_go.py` 를 자동 설치합니다. 빠지면 다시 꽂을 때 다시 연결합니다.
- **VLM**: Ollama 가 켜져 있으면 자동으로 붙습니다. 꺼져 있으면 기다리지 않고 규칙으로 동작합니다.
- **설정**: `data/` 폴더가 처음 실행 때 만들어집니다 (손 영역 · 내려놓기 각도 · 카메라 선택).

---

## 6. 사용 방법

1. 서보 전원 어댑터를 켭니다. 대시보드 맨 위의 **로봇** 칸이 초록이면 연결된 것입니다.
2. 카메라 칸에서 손바닥이 사각형(손 영역) 안에 들어오는지 확인합니다. 카메라가 없으면 **[+ 카메라 추가]** 로 고릅니다.
3. 입력창에 `빨간 공 줘` 를 입력하고 **[가져오기]** — 또는 **[말하기]** 를 누르고 4초 안에 말합니다. 빠른 버튼을 눌러도 됩니다.
4. 로봇 손이 펴지면 **요청한 공을 손바닥에 올리고 손을 뺍니다.**
5. 맞는 공이면 쥐고 → 내려놓고 → 돌아옵니다. 다른 공이면 손목을 흔듭니다(NG) — 공을 치우고 맞는 공을 올리십시오.

| 조작 | 방법 |
|---|---|
| 멈추기 | **[비상 정지]** 버튼 · `Space` 키 · micro:bit **A+B** 동시 |
| 하던 작업 취소 · 처음 상태로 | **[리셋]** (신호등 아래) |
| 전체 화면 | `F` 키 또는 맨 위 **[전체 화면]** |
| 내려놓기 각도 · 로그 | 맨 위 **[로그 · 설정]** |

---

## 7. 비상정지

```mermaid
flowchart LR
    BTN["비상정지 버튼"] -->|"NC 접점 ①"| P["서보 전원선에 직렬<br/>누르면 즉시 전원 차단"]
    BTN -->|"NC 접점 ②"| S["USB-시리얼 어댑터<br/>출력선(RTS/DTR) ↔ 입력선(CTS/DSR/DCD/RI)"]
    S --> SW["프로그램이 1초에 수십 번 검사<br/>10초 넘게 끊기면 정지 잠금"]
    SW --> L["로봇에 STOP 반복 전송<br/>STOP · PING · VER 외 명령 차단"]
```

- **즉시 멈추는 것은 하드웨어 경로(접점 ①)** 입니다. PC 나 micro:bit 가 멈춰 있어도 서보 전원이 끊깁니다.
- 접점 ② 는 프로그램이 버튼 상태를 알기 위한 감시 회로입니다. 버튼 눌림 · 선 끊김 · 어댑터 빠짐을 모두 '정지'로 봅니다.
- 처음 한 번 대시보드 맨 위의 **비상정지** 칸을 눌러 **[스위치 등록]** 을 합니다 (찾기 → 누르기 → 풀기). 다음 실행부터는 자동으로 찾습니다.
- 해제: 버튼을 돌려 풀고 → 화면에서 해제를 누릅니다. **버튼을 풀기만 해서는 로봇이 움직이지 않습니다.**
- 버튼이 없어도 프로그램은 동작합니다 (화면 [비상 정지] · Space · micro:bit A+B 로 멈춤).

---

## 8. 폴더 구조

```
ai-hand/
├── handover_app.py          서버: 카메라 · 인식 · 로봇 연결 · 대시보드 (http://127.0.0.1:8090)
├── index.html               대시보드 화면
├── controller/
│   ├── handover.py          받기 작업 단계 (대기 → 요청 → 받기 → 확인 → 잡기 → 내려놓기 → 복귀)
│   └── estop.py             비상정지 감시 · 정지 잠금 · 스위치 등록
├── vision/
│   ├── parts.py             공 찾기 · 화면 변화 감지 (색 규칙)
│   └── vlm_bridge.py        VLM(Ollama) 연결: 문장 이해 · 손 위 공 확인
├── vlm_go/                  팀원 코드 — 고치지 않고 그대로 씀
│   ├── vlm_go.py            ask_vlm (공 판정) · Voice (Whisper 음성 인식)
│   └── microbit_go.py       micro:bit 펌웨어 (자동 설치됨)
├── sim/                     대시보드의 3D 손 그림
├── models/                  YOLO 모델 (--model 로 쓸 때만)
├── tests/                   자동 테스트
├── docs/
│   ├── HANDOFF.md           인수인계 메모 (자세한 판단 방식 · 바뀐 점)
│   └── images/              README 사진
├── vlm_eval.py              VLM 효과 측정 (발표용)
├── setup_windows.bat · run_windows.bat     Windows 설치 · 실행
├── setup_mac.command · run_mac.command     macOS 설치 · 실행
└── requirements.txt
```

실행하면 생기는 폴더 (GitHub 에는 올리지 않음): `.venv/`(설치된 패키지), `data/`(설정), `logs/` · `runs/`(실행 기록 · 녹음).

---

## 9. 실행 옵션

`run_windows.bat` / `run_mac.command` 뒤에 붙입니다. 예: `run_windows.bat --port COM5`

| 옵션 | 설명 |
|---|---|
| `--mock` | 로봇 없이 모의 micro:bit 로 실행 |
| `--port COM5` · `--port /dev/cu.usbmodemXXXX` | micro:bit 포트 직접 지정 (생략하면 자동 탐색) |
| `--camera 1` | 처음 열 카메라 번호 (대시보드에서도 바꿀 수 있음) |
| `--no-vlm` | VLM 을 끄고 단어 규칙 · 색 규칙만 사용 |
| `--vlm-model gemma3:4b` | 사용할 Ollama 모델 |
| `--http-port 8090` | 대시보드 주소의 포트 |
| `--no-browser` | 브라우저를 자동으로 열지 않음 |
| `--model 경로.pt` | red/blue/green 클래스 YOLO 모델을 쓸 때만 |

---

## 10. 문제 해결

| 증상 | 해결 |
|---|---|
| 로봇 칸이 "연결 끊김" | micro:bit USB 케이블을 확인하십시오. 다른 프로그램(MakeCode · 시리얼 모니터)이 포트를 쓰고 있으면 끄십시오. |
| 연결은 됐는데 손이 안 움직임 | 서보 전원 어댑터가 켜져 있는지, 비상정지 버튼이 풀려 있는지 확인하십시오. |
| 카메라 칸이 "카메라 꺼짐" | **[+ 카메라 추가]** 에서 미리보기를 보고 고르십시오. macOS 는 카메라 권한을 확인하십시오. |
| VLM 꺼짐 | Ollama 를 켜고 `ollama pull gemma3:4b` 를 실행하십시오. 꺼져 있어도 색 규칙으로 동작합니다. |
| 공을 올려도 쥐지 않음 | 공이 카메라의 손 영역(사각형) 안에 있는지, 손을 뺐는지 확인하십시오. 그래도 안 되면 **[리셋]** 후 다시 요청하십시오. |
| [말하기] 가 안 됨 | 음성 패키지를 설치하십시오: `pip install -r vlm_go/requirements-voice.txt` (macOS 는 마이크 권한도 확인). |
| macOS 에서 "Python 3.10 이상이 없습니다" | python.org 또는 Homebrew 로 Python 3.12 를 설치한 뒤 `setup_mac.command` 를 다시 실행하십시오. |

---

## 11. 테스트

```bash
python -m unittest discover -s tests
```
로봇 · 카메라 없이 실행됩니다 (124개).

더 자세한 판단 방식과 바뀐 점은 [`docs/HANDOFF.md`](docs/HANDOFF.md) 에 있습니다.
