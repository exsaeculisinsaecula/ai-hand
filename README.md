# AI-HAND: 로컬 VLM과 음성 인식을 이용한 색 공 전달 로봇 손

**AI-HAND: A Speech- and VLM-Guided Robotic Hand for Colour-Specific Object Handover, Running Fully On-Device**

> 팀 AI-HAND · 2026년 12월 · 저장소 기준 버전 `377d121` 이후 (펌웨어 `5-go`)

![대시보드 — 공을 기다리는 화면](docs/images/dashboard_receive.png)

---

## 초록 (Abstract)

작업자가 **"빨간 공 줘"** 라고 말하거나 입력하면, 로봇 손이 손을 펴고 기다립니다. 작업자가 손바닥에 공을 올리면 카메라가 **무언가 놓였는지**를 감지하고, 시각-언어 모델(VLM)이 **요청한 색의 공인지** 판정합니다. 맞으면 쥐고 → 손목을 돌려 내려놓고 → 정면으로 돌아오며, 다른 색이면 손목을 흔들어(NG) 알립니다.

모든 인식은 **노트북 안에서** 동작합니다. 문장 이해와 공 색 판정은 **Gemma 3 4B**(Ollama, 4-bit 양자화)가, 음성 인식은 **Whisper small**(faster-whisper, CPU int8)이 맡습니다. 그래서 설치가 끝나면 인터넷 없이 실행됩니다. 색 판정은 "빨간 공이 있는가 / 파란 공이 있는가 / 초록 공이 있는가"를 **세 번 따로 묻는 이진 질의**로 하고, 답이 하나만 참일 때에만 그 색을 받아들입니다. 안전을 위해 **물리 비상정지(NC 접점 2개)** 와 소프트웨어 정지 잠금을 함께 둡니다.

이 PC(RTX 4060)에서 잰 결과는 다음과 같습니다([5장](#5-실험)).

| 측정 항목 | 결과 | 조건 |
|---|---|---|
| 손 위 공 색 판정 정확도 | **40 / 40 (100 %)** | 합성 손바닥 사진 4종 × 10장 (빨강 · 파랑 · 초록 · 빈 손) |
| 색 판정 1건의 시간 (VLM 질의 3회) | **중앙값 1.48 s** (1.45 – 1.52 s) | 같은 조건 |
| 요청 문장 해석 정답률 | 단어 규칙만 21 / 30 → **규칙 + VLM 29 / 30** | 비유 · 오타 · 부정 · 영어 · 거절 문장 30개 |
| 음성 인식 글자 오류율(CER) | **9.4 %** (깨끗함) · 38.6 % (SNR 10 dB) · 86.9 % (SNR 0 dB) | 한국어 합성 음성 15문장 × 잡음 3단계 |
| 자동 테스트 | **163개 통과** (2개 건너뜀) | 로봇 · 카메라 없이 |

> **한계.** 위 정확도는 **합성 사진과 합성 음성**으로 잰 값입니다. 실제 공 · 웹캠 · 사람 목소리로는 아직 같은 방법으로 재지 않았습니다([7장](#7-한계와-향후-과제)).

---

## 목차

1. [서론](#1-서론)
2. [시스템 구성](#2-시스템-구성)
3. [방법](#3-방법)
4. [사용한 모델의 사양](#4-사용한-모델의-사양)
5. [실험](#5-실험)
6. [대시보드](#6-대시보드)
7. [한계와 향후 과제](#7-한계와-향후-과제)
8. [설치와 실행](#8-설치와-실행)
9. [사용 방법](#9-사용-방법)
10. [실행 옵션 · 문제 해결 · 테스트](#10-실행-옵션--문제-해결--테스트)
11. [폴더 구조](#11-폴더-구조)
12. [참고 문헌](#12-참고-문헌)

---

## 1. 서론

### 1.1 문제

사람과 로봇이 물건을 주고받을 때 로봇은 세 가지를 알아야 합니다. **① 무엇을 원하는지**(자연어 요청), **② 무엇이 손에 올라왔는지**(시각 확인), **③ 언제 움직여도 안전한지**(사람 손이 빠졌는지, 비상정지). 이 프로젝트는 팔이 없는 **서 있는 로봇 손**(손가락 서보 5개 + 손목 회전 서보 1개)으로 이 세 가지를 풉니다. 사람이 손바닥에 공을 올려 주면, 로봇은 요청한 색인지 확인한 뒤 쥐고, 손목을 돌려 내려놓습니다.

### 1.2 설계 원칙

| 원칙 | 구현 |
|---|---|
| **인터넷 없이** | VLM(Gemma 3 4B)과 음성 인식(Whisper small)을 모두 노트북에서 실행 |
| **팀원 코드는 고치지 않고 그대로** | 공 판정 함수 `ask_vlm`, 음성 `Voice`, micro:bit 펌웨어는 팀원의 `vlm_go/` 를 불러서만 씀 (테스트가 파일이 바뀌지 않았는지 확인) |
| **판정은 VLM, 감지는 영상 처리** | "무언가 놓였는가"는 빠른 화면 변화 감지로, "어떤 색 공인가"는 VLM으로 나눔 |
| **모르면 움직이지 않음** | VLM이 두 색을 동시에 말하거나 아무것도 못 보면 쥐지도 NG 하지도 않고 다시 물음 |
| **VLM이 없어도 동작** | Ollama가 꺼져 있으면 단어 규칙 · HSV 색 규칙으로 자동 전환 |
| **안전은 하드웨어 우선** | 비상정지 접점 ①이 서보 전원을 직접 끊음 (PC · micro:bit와 무관) |

### 1.3 기여

1. 팀원의 "있는가?" 함수를 그대로 쓰면서 다른 색 · 빈 손 · 애매를 구별하는 **색별 이진 질의(3회)와 단일 참 규칙**([3.5](#35-vlm-색-판정-색별-이진-질의)).
2. VLM 호출을 필요한 순간에만 하도록 하는 **화면 변화 기반 '놓임' 감지와 정지 판정**([3.4](#34-놓임-감지-화면-변화--정지-판정)).
3. 문장 이해를 **규칙 전처리 + JSON 스키마로 출력을 강제한 VLM**으로 나눈 해석기([3.2](#32-요청-이해-규칙-전처리--vlm)).
4. 버튼 · 배선 · 어댑터 고장을 0.1 초 안에 '정지'로 바꾸는 **비상정지 감시**(라즈베리 파이 GPIO · USB 어댑터)([3.8](#38-안전-3중-비상정지)).

---

## 2. 시스템 구성

### 2.1 전체 흐름

```mermaid
flowchart LR
    A(["대기"]) -->|"요청 (글자 · 음성)<br/>'빨간 공 줘'"| B["요청<br/>OPEN 손 펴기"]
    B --> C["받기<br/>손바닥을 지켜봄"]
    C -->|"무언가 놓이고<br/>6프레임 정지"| D{"확인<br/>VLM 세 색 질의"}
    D -->|"요청한 색"| E["잡기<br/>GRIP"]
    D -->|"다른 색"| F["NG<br/>손목 흔들기"]
    D -->|"없음 · 애매"| C
    F -->|"공을 치우면"| C
    E --> G["내려놓기<br/>PLACE 손목 180°"]
    G --> H["복귀<br/>손이 비었는지 VLM 확인"]
    H --> A
```

<p align="center"><sub>그림 1. 작업 흐름. 모든 단계는 대시보드의 단계 막대(대기 → 요청 → 받기 → 확인 → 잡기 → 내려놓기 → 복귀)에 그대로 보입니다.</sub></p>

### 2.2 하드웨어

```mermaid
flowchart LR
    subgraph PC["노트북 (Windows / macOS)"]
        APP["handover_app.py<br/>서버 · 인식 · 로봇 제어"]
        WEB["대시보드<br/>http://127.0.0.1:8090"]
        OLL["Ollama<br/>Gemma 3 4B"]
        STT["faster-whisper<br/>Whisper small"]
    end
    MIC["마이크"] -->|"16 kHz 모노 4 초"| STT
    STT --> APP
    CAM["USB 웹캠<br/>손바닥을 위에서 비춤"] -->|"영상"| APP
    APP <-->|"USB 시리얼 115200<br/>OPEN · GRIP · PLACE · NG · HOME · STOP"| MB["micro:bit V2<br/>MicroPython 펌웨어 5-go"]
    MB -->|"UART 115200 (P12/P8)<br/>서보 패킷"| SB["서보 제어 보드"]
    SB --> HAND["로봇 손<br/>손가락 서보 1–5 · 손목 서보 6"]
    PWR["서보 전원 어댑터"] --> ES1["비상정지 NC 접점 ①"] --> SB
    ES2["비상정지 NC 접점 ②"] <-->|"C → GND(6번) · NC → GPIO17(11번)"| RPI["라즈베리 파이 GPIO<br/>--estop-gpio-input 17"] --> APP
    ES2 -.->|"또는 RTS/DTR ↔ CTS/DSR/DCD/RI"| USBS["USB-시리얼 어댑터<br/>CH340 · CP2102 · FT232"] -.-> APP
    APP <--> WEB
    APP <-->|"사진 + 질문 (REST)"| OLL
```

<p align="center"><sub>그림 2. 하드웨어 연결. 비상정지 버튼 하나에 NC 접점 두 개를 씁니다. ①은 서보 전원을 직접 끊고, ②는 프로그램이 버튼 상태를 감시하는 회로입니다. 라즈베리 파이에서는 GPIO17로, 노트북에서는 USB-시리얼 어댑터로 감시합니다.</sub></p>

| 부품 | 사양 · 역할 |
|---|---|
| 제어 PC | 개발 · 측정: Windows 11, AMD Ryzen 5 7500F, NVIDIA RTX 4060, RAM 32 GB · 시연: MacBook Air 15 (Apple Silicon) · 라즈베리 파이 (GPIO 비상정지) |
| 마이크로컨트롤러 | BBC micro:bit V2, MicroPython. USB 시리얼(115200 bps)로 PC 명령을 받고, 같은 UART를 P12/P8 로 잠깐 바꿔 서보 패킷을 보냄 |
| 서보 | 1 = 엄지, 2–5 = 검지 – 새끼, 6 = 손목 회전. 펼침 / 쥠 각도는 팀 보정값 (엄지 50°↔130°, 나머지 130°↔50°) |
| 카메라 | USB 웹캠 1대. 손바닥이 화면 가운데 사각형(손 영역)에 오도록 고정 |
| 비상정지 | NC 접점 2개짜리 버튼. 감시는 라즈베리 파이 GPIO17 (C → GND 물리 6번, NC → GPIO17 물리 11번) 또는 USB-시리얼 어댑터 |

### 2.3 소프트웨어 구조

```mermaid
flowchart TB
    subgraph Browser["브라우저"]
        UI["index.html<br/>대시보드 · 3D 손 (sim/)"]
    end
    subgraph Server["handover_app.py (Python 3.10+)"]
        HTTP["HTTP 서버<br/>/api/state · /api/action · /api/video (MJPEG)"]
        CAMT["카메라 스레드<br/>읽기 · JPEG"]
        INF["인식 스레드<br/>화면 변화 · 색 규칙"]
        TASKT["작업 스레드 (20 Hz)<br/>상태 머신 · 안전 확인"]
        VOICE["음성 스레드"]
        RL["RobotLink<br/>포트 탐색 · 재연결 · 펌웨어 자동 설치"]
    end
    TASK["controller/handover.py<br/>HandoverTask (7단계 상태 머신)"]
    EST["controller/estop.py<br/>EStop · GuardedLink"]
    VIS["vision/parts.py<br/>detect_change · 색 규칙 · 단어 규칙"]
    VLM["vision/vlm_bridge.py<br/>VlmBridge (Ollama REST)"]
    TEAM["vlm_go/vlm_go.py (팀원 코드 그대로)<br/>ask_vlm · Voice"]
    FW["vlm_go/microbit_go.py<br/>micro:bit 펌웨어"]

    UI <--> HTTP
    CAMT --> INF --> TASKT
    TASKT --> TASK
    TASK --> VLM --> TEAM
    VOICE --> TEAM
    INF --> VIS
    TASK -->|"로봇 명령"| EST -->|"허용된 명령만"| RL -->|"USB"| FW
```

<p align="center"><sub>그림 3. 소프트웨어 모듈과 스레드. 작업 상태 머신은 로봇 명령을 반드시 <code>GuardedLink</code>(비상정지 관문)를 거쳐서만 보냅니다.</sub></p>

| 모듈 | 줄 수 | 역할 |
|---|---:|---|
| `handover_app.py` | 1,352 | HTTP 서버, 카메라 · 인식 · 작업 · 음성 스레드, `RobotLink`(micro:bit 자동 연결 · 2 초 PING · 펌웨어 버전 확인 후 raw REPL로 자동 설치) |
| `controller/handover.py` | 840 | 받기 작업 상태 머신, VLM 결과 해석, 실적(완료 · 실패 · NG · 평균 시간) |
| `controller/estop.py` | 1,041 | 비상정지 감시(50 Hz, 2번 연속 이상이면 정지), GPIO GND · 루프 방식과 USB-시리얼 어댑터, 정지 잠금, 명령 차단, 스위치 등록 |
| `vision/parts.py` | 331 | 화면 변화 감지, HSV 색 규칙, kNN(선택), 단어 규칙 요청 해석 |
| `vision/vlm_bridge.py` | 359 | Ollama 연결 감시(10 초), 요청 해석, 팀원 `ask_vlm` 세 색 질의, 관찰 설명 |
| `vlm_go/vlm_go.py` | 598 | **팀원 코드.** `ask_vlm`(공 판정), `Voice`(Whisper 음성 인식) |
| `vlm_go/microbit_go.py` | 297 | **팀원 펌웨어.** 명령 처리, 코사인 보간 동작, 동작 중 STOP 확인 |
| `index.html` · `sim/` | 3,939 · 3,149 | 대시보드, 3D 손(실물 자세를 따라 그림) |

---

## 3. 방법

### 3.1 작업 상태 머신

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> REQUEST: 요청 해석 성공 / OPEN
    REQUEST --> RECEIVE: DONE,OPEN
    RECEIVE --> VERIFY: 놓임 + 6프레임 정지 / VLM 세 색 질의 시작
    VERIFY --> GRIP: 요청한 색 / GRIP
    VERIFY --> VERIFY: 다른 색 / NG
    VERIFY --> RECEIVE: 없음 · 애매 (2.5 s 뒤 다시)
    VERIFY --> RECEIVE: DONE,NG (공을 치울 때까지 판정 보류)
    GRIP --> PLACE: DONE,GRIP / PLACE,180
    PLACE --> HOME: DONE,PLACE
    HOME --> IDLE: 손 빔 확인 (VLM) → 완료
    HOME --> IDLE: 공이 남음 → 실패
    REQUEST --> IDLE: 비상정지 · 연결 끊김 · 10 s 무응답
    RECEIVE --> IDLE: 비상정지 · 연결 끊김
    GRIP --> IDLE: ERR · 비상정지
    PLACE --> IDLE: ERR · 비상정지
```

<p align="center"><sub>그림 3-1. 상태 전이. 로봇 명령을 보낸 뒤 10 초 안에 <code>DONE</code> 이 오지 않으면 정지합니다. [리셋]은 어느 단계에서든 손을 펴고 정면으로 되돌립니다(비상정지 중에는 거절).</sub></p>

한 번의 전달에서 PC와 micro:bit, VLM이 주고받는 메시지는 다음과 같습니다.

```mermaid
sequenceDiagram
    autonumber
    actor W as 작업자
    participant D as 대시보드
    participant S as handover_app
    participant V as Ollama (Gemma 3 4B)
    participant M as micro:bit
    W->>D: "빨간 공 줘" (글자 또는 [말하기])
    D->>S: POST /api/action {request}
    S->>V: 요청 해석 (JSON 스키마)
    V-->>S: {"part":"빨간 공"}
    S->>M: OPEN
    M-->>S: DONE,OPEN (0.7 s)
    W->>W: 손바닥에 공을 올리고 손을 뺌
    S->>S: 화면 변화 감지 + 6프레임 정지
    loop 빨간 공 · 파란 공 · 초록 공
        S->>V: ask_vlm(손 영역 사진, 색)
        V-->>S: {"found": true | false}
    end
    S->>M: GRIP
    M-->>S: DONE,GRIP (1.5 s)
    S->>M: PLACE,180
    M-->>S: DONE,PLACE (회전 1.5 s + 펴기 0.7 s + 0.3 s + 복귀 1.5 s)
    S->>V: ask_vlm(손 영역 사진, "빨간 공")
    V-->>S: {"found": false} → 손 비었음 → 완료
```

![그림 4. 전달 1회의 시간 구성](docs/images/fig_timeline.png)

<p align="center"><sub>그림 4. 전달 1회의 시간 구성. 로봇 동작 시간은 펌웨어 설정값(+80 ms 여유)이고, VLM · 음성 시간은 5장의 측정 중앙값입니다. 사람이 공을 올리는 시간은 뺐습니다.</sub></p>

### 3.2 요청 이해: 규칙 전처리 + VLM

요청 문장은 다음 순서로 처리합니다(`vision/vlm_bridge.py` `interpret`).

```mermaid
flowchart LR
    T["입력 문장"] --> E{"비었나?"}
    E -->|"예"| X1["다시 물음"]
    E -->|"아니오"| M{"색 단어가<br/>2개 이상?"}
    M -->|"예"| X2["거절: 한 가지 색만"]
    M -->|"아니오"| C{"색을 짐작할<br/>말이 있나?"}
    C -->|"없음 ('공 줘')"| X1
    C -->|"있음"| O{"Ollama<br/>연결?"}
    O -->|"아니오"| R["단어 규칙<br/>parse_request"]
    O -->|"예"| G["Gemma 3 4B<br/>JSON 스키마 강제"]
    G -->|"응답 실패"| R
    G --> L["빨간 · 파란 · 초록 공 / 모름"]
    R --> L
```

- **단어 규칙**(`parse_request`)은 색 단어(빨간 · 빨강 · 붉은 · 레드 · red …)와 부정 표현("A 말고 B", "A 빼고", "아니고")을 처리합니다.
- **VLM 앞의 두 가지 거름망**은 실험에서 찾은 작은 모델의 약점을 막습니다. ① 색이 없는 "공 줘"를 Gemma가 빨강으로 짐작함 → `has_clue` 가 VLM 전에 되묻습니다. ② "빨간 공이랑 파란 공"에서 하나를 골라 버림 → `mentioned_colors` 가 거절합니다.
- **VLM 출력은 JSON 스키마로 강제합니다**(Ollama structured outputs [5]). `part` 는 `enum: ["빨간 공","파란 공","초록 공","모름"]` 이라 목록 밖의 답이 나올 수 없습니다. 온도는 0입니다.

<details>
<summary>요청 해석 프롬프트 (전문)</summary>

```text
너는 공 전달 로봇의 요청 해석기다. 작업자가 입력한 문장이 아래 공 중 무엇을 원하는지 고른다.
공 목록:
- 빨간 공: 빨간색 공 (붉은색·레드, 사과·딸기·소방차·토마토 색)
- 파란 공: 파란색 공 (푸른색·블루, 하늘·바다 색)
- 초록 공: 초록색 공 (녹색·그린, 풀·나뭇잎·잔디 색)

요청: "{text}"

규칙
- 요청은 한국어 구어체나 영어다. 별명·비유·오타·띄어쓰기 없는 말도 해석한다 (예: "사과 색 공" → 빨간 공).
- "A 말고 B", "A 아니고 B"처럼 부정이 있으면 원하는 쪽(B)을 고른다.
- 색을 짐작할 단서가 전혀 없으면(예: "공 줘", "아무거나") 짐작하지 말고 "모름".
- 목록에 없는 색(노랑 등), 두 가지 이상을 동시에 요구, 공과 무관한 말, 어느 쪽인지 정할 수 없으면 "모름".
JSON 으로만 답한다: {"part": "빨간 공 / 파란 공 / 초록 공 / 모름 중 하나", "reason": "짧은 근거"}
```
</details>

### 3.3 음성 입력

대시보드의 **[말하기]** 는 팀원 코드 `vlm_go.Voice` 를 고치지 않고 부릅니다. 마이크에서 **4 초 동안 16 kHz 모노**로 녹음하고(최대 진폭이 0.003보다 작으면 마이크 권한 문제로 보고 버림), faster-whisper로 한국어 글자로 바꾼 뒤, **글자 입력과 똑같이** 3.2의 해석기로 넘깁니다. 프로그램을 시작할 때 모델을 미리 올려 두므로 첫 [말하기]도 느리지 않습니다. 설정은 [4.2](#42-음성-인식-whisper-small--faster-whisper)에 정리했습니다.

### 3.4 놓임 감지: 화면 변화 + 정지 판정

VLM 질의는 1회에 약 0.5 초가 걸리므로 매 프레임 부를 수 없습니다. 그래서 **"무언가 놓였는가"는 색과 관계없는 화면 변화로** 먼저 보고, 놓인 것이 멈췄을 때에만 VLM을 부릅니다(`vision/parts.py` `detect_change`).

1. 손이 펴진 직후(받기 단계에 들어갈 때)의 프레임을 **빈 손 배경** $B$ 로 저장합니다.
2. 현재 프레임 $I$ 와 배경을 폭 640 px로 줄이고 가우시안 블러(5×5)를 한 뒤, 손 영역 안에서 채널별 차이의 최댓값을 구합니다.

$$D(x,y)=\max_{c\in\lbrace B,G,R\rbrace }\left|I_c(x,y)-B_c(x,y)\right|,\qquad M(x,y)=\mathbf{1}\left[D(x,y)>32\right]$$

3. $M$ 에 열림(3×3) · 닫힘(7×7, 2회) 연산을 하고 가장 큰 덩어리의 넓이 비율 $r=A_{\text{blob}}/A_{\text{ROI}}$ 을 구합니다. $r\ge0.004$ 이면 "놓임"이고, 점수는 $\min(0.95,\;0.5+2r)$ 입니다.
   기준 0.4 %는 1280×720 화면에서 지름 35–60 px인 공이 손 영역(화면의 40 % × 56 %)의 0.5–1.5 %만 차지한다는 실측에 맞춘 값입니다(예전 기준 2.5 %에서는 공을 올려도 감지되지 않았습니다).
4. **정지 판정.** 다음 두 조건이 **연속 6번**(작업 루프 50 ms 주기, 약 0.3 초) 이어지면 VLM에 넘깁니다.
   - 덩어리 상자의 이동이 가로 · 세로 모두 24 px 이하
   - 손 영역의 움직임(폭 160 px 회색조 영상의 프레임 간 평균 절대 차이)이 6.0 이하 — 사람 손이 빠졌다는 뜻

### 3.5 VLM 색 판정: 색별 이진 질의

손 영역(+12 % 여유)을 잘라 팀원 함수 `ask_vlm(사진, 대상)` 에 **빨간 공 · 파란 공 · 초록 공을 하나씩** 묻습니다. `ask_vlm` 은 사진을 긴 변 1024 px 이하로 줄여 JPEG(품질 90)로 보내고, 답을 `{"found": boolean}` 스키마로 강제합니다.

<details>
<summary>팀원 <code>ask_vlm</code> 프롬프트와 스키마 (전문)</summary>

```text
사용자가 '{target}'을(를) 찾고 있어. 이 사진 안에 {target}이(가) 명확하게 있으면 오직 {"found": true}라고 대답하고,
없거나 헷갈리면 {"found": false}라고만 대답해. 다른 말은 절대 하지 마.
```
```json
{"type": "object", "properties": {"found": {"type": "boolean"}}, "required": ["found"]}
```
</details>

색 집합을 $C=\lbrace \text{빨강},\text{파랑},\text{초록}\rbrace$, 참이라고 답한 색의 집합을 $F$ 라 하면 판정은 다음과 같습니다.

$$F=\lbrace \,c\in C\ :\ \mathrm{ask}(I,c)=\mathrm{true}\,\rbrace$$

$$\hat c=\begin{cases}c & F=\lbrace c\rbrace \\ \text{없음} & F=\varnothing\\ \text{애매} & |F|\ge2\end{cases}$$

```mermaid
flowchart TB
    P["손 영역 사진"] --> Q1["ask_vlm: 빨간 공?"] --> Q2["ask_vlm: 파란 공?"] --> Q3["ask_vlm: 초록 공?"]
    Q1 & Q2 & Q3 -.->|"한 번이라도 응답 없음"| RULE["HSV 색 규칙으로 판정 (3.6)"]
    Q3 --> N{"참이라고 답한 색의 수"}
    N -->|"1, 요청과 같음"| GRIP["GRIP 쥐기"]
    N -->|"1, 요청과 다름"| NG["NG 손목 흔들기"]
    N -->|"0"| WAIT["대기 · 2.5 s 뒤 다시 질의<br/>3번 연속이면 배경 다시 찍기"]
    N -->|"2 이상"| TIE{"색 규칙 점수 ≥ 0.6 이고<br/>그 색이 F 안에 있나?"}
    TIE -->|"예"| PICK["그 색으로 결정"]
    TIE -->|"아니오"| WAIT2["대기 · 2.5 s 뒤 다시 질의<br/>(배경은 그대로)"]
```

<p align="center"><sub>그림 3-2. 색 판정 규칙. "없음"이 세 번 이어질 때에만 지금 화면을 빈 손 배경으로 다시 찍습니다. 한두 번 만에 다시 찍으면 손 위의 공이 '빈 손'의 일부가 되어 다시는 쥐지 않기 때문입니다.</sub></p>

**왜 "어떤 색인가?"를 한 번 묻지 않고 세 번 묻는가.** ① 팀원의 `ask_vlm` 은 "대상이 있는가"만 답하는 함수이고, 이를 고치지 않고 쓰기로 했습니다. ② 이전 방식(요청한 색 하나만 묻기)은 "요청한 색이 아님"까지만 알 수 있어서, 다른 색 공(→ NG)과 빈 손(→ 기다림)을 구별하지 못했습니다. 세 색을 모두 물으면 **다른 색 · 없음 · 애매**를 따로 알 수 있고, 두 색 이상이 참이면 모델이 확신하지 못한다는 신호로 쓸 수 있습니다. 비용은 질의가 3배로 늘어나는 것입니다(색 판정 1건 약 1.5 초, [5.2](#52-손-위-공-색-판정)).

**나머지 VLM 사용처.**
- **손 빔 확인.** 내려놓고 1.5 초 뒤 요청한 색 하나만 물어(`found=false` 이면 완료) 공이 손에 남았는지 봅니다.
- **화면 표시용 공 색.** 손 영역 안의 공 위치(색 규칙의 덩어리)마다 세 색 질의를 따로 돌려 영상 위에 이름을 붙입니다. 쥐기 판정과 다른 작업 줄을 쓰고, 한 번에 한 공만 물어 Ollama를 오래 붙잡지 않습니다. 결과는 공 중심을 48 px 칸으로 나눈 키로 캐시합니다(최대 48개).
- **관찰.** 쥐기 승인 직후 손 사진의 물체 · 색 · 개수 · 위치 · 상태 · 주변을 JSON으로 설명받아 화면에만 보여 줍니다(판정에는 쓰지 않음).

### 3.6 대체 경로: HSV 색 규칙

Ollama가 꺼졌거나 세 질의 중 하나라도 답이 없으면 색 규칙으로 판정합니다(`vision/parts.py` `rule_classify`). 손 영역에서 채도 $S\ge110$, 명도 $V\ge50$(OpenCV 0–255)인 가장 큰 덩어리의 색상을 **원형 평균**으로 구합니다.

$$\bar h=\operatorname{atan2}\!\left(\tfrac1n\textstyle\sum\sin h_i,\ \tfrac1n\sum\cos h_i\right)$$

| 색상 $\bar h$ | 판정 | 점수 |
|---|---|---|
| $\bar h<25^\circ$ 또는 $\bar h\ge320^\circ$ | 빨간 공 | $\min(0.9,\ 0.5+0.4\,\bar s)$ |
| $75^\circ\le\bar h<170^\circ$ | 초록 공 | 〃 |
| $180^\circ\le\bar h<270^\circ$ | 파란 공 | 〃 |
| 그 밖 (경계 색) | 가장 가까운 중심색 (0° · 120° · 220°) | 0.4 |

색마다 샘플 사진이 2장 이상 있으면 같은 특징 $[\tfrac{\cos\bar h+1}{2},\tfrac{\sin\bar h+1}{2},\bar s,\bar v]$ 으로 $k$-최근접($k=3$, 거리 역수 가중) 분류를 씁니다. 색 규칙도 판단하지 못하면 작업자 확인을 기다립니다.

### 3.7 로봇 제어

**명령 프로토콜** (USB 시리얼 115200 bps, 한 줄에 명령 하나):

| 명령 | 응답 | 동작 | 시간 |
|---|---|---|---|
| `PING` / `VER` | `ACK` / `VER,5-go` | 연결 확인(2 초마다) · 펌웨어 버전 | — |
| `OPEN` | `DONE,OPEN` | 손 펴기 | 0.7 s |
| `GRIP` | `DONE,GRIP` | 쥐기 | 1.5 s |
| `PLACE,<각도>` | `DONE,PLACE` | 손목 회전 → 펴기 → 0.3 s → 정면 복귀 | 약 4.2 s |
| `NG` | `DONE,NG` | 손목 70°↔110° 두 번 흔들고 정면 | 약 1.7 s |
| `HOME` | `DONE,HOME` | 정면 + 손 펴기, 정지 해제 | 0.7 s |
| `STOP` | `ACK` | 즉시 정지, `HOME` 전까지 동작 명령 거부(`ERR,STOPPED`) | — |
| (보드 버튼) | `EVT,BTN_A` · A+B = `STOP` | 수동 확인 · 보드에서 정지 | — |

**서보 패킷.** micro:bit의 UART는 하나뿐이어서, 서보 패킷을 보낼 때만 P12(TX)/P8(RX)로 바꿨다가 USB로 되돌립니다. 각도 $\theta$ 는 펄스 폭 $p=500+\tfrac{2000\,\theta}{180}$ µs로 바꿔 10바이트 패킷(`55 55 08 03 01 durL durH id posL posH`)으로 보냅니다.

**부드러운 동작.** 모든 동작은 60 ms 간격의 코사인 보간으로 나눠 보내고, 단계마다 USB로 돌아와 `STOP` 이 왔는지 확인합니다. 그래서 움직이는 도중에도 멈출 수 있습니다.

$$\theta(t)=\theta_0+(\theta_1-\theta_0)\,\frac{1-\cos(\pi t/T)}{2},\qquad 0\le t\le T$$

대시보드의 3D 손은 같은 식으로 실물 자세를 따라 그립니다(`controller/handover.py` `pose`).

**자동 연결.** `RobotLink` 는 micro:bit(USB VID `0x0D28`)를 Windows · macOS · Linux에서 찾고, 펌웨어 버전이 `5-go` 가 아니면 raw REPL로 `main.py` 를 128바이트씩 써 넣어 자동 설치합니다(실패하면 2회까지, 그 뒤 60 초 쉬고 다시). 2 초마다 `PING`, 5 초 동안 응답이 없으면 '응답 없음'으로 표시하고, USB를 다시 꽂으면 다시 연결합니다.

### 3.8 안전: 3중 비상정지

```mermaid
flowchart LR
    BTN["비상정지 버튼"] -->|"NC 접점 ①"| P["서보 전원선에 직렬<br/>누르면 즉시 전원 차단"]
    BTN -->|"NC 접점 ② (셋 중 하나)"| W{"감시 배선"}
    W -->|"라즈베리 파이 GND 방식<br/>--estop-gpio-input 17"| G1["C → GND (물리 6번)<br/>NC → GPIO17 (물리 11번, 내부 풀업)"]
    W -->|"라즈베리 파이 루프 방식<br/>--estop-gpio 17,27"| G2["GPIO17 → 1kΩ → C<br/>NC → GPIO27 (내부 풀다운)"]
    W -->|"USB-시리얼 어댑터 (기본)"| S["RTS/DTR → C<br/>NC → CTS/DSR/DCD/RI"]
    G1 --> SW["50 Hz 감시<br/>2번 연속 이상 = 정지 (0.1 s 안)"]
    G2 --> SW
    S --> SW
    SW --> L["정지 잠금"]
    PCBTN["화면 [비상 정지] · Space 키"] --> L
    MBBTN["micro:bit A+B"] --> L
    L --> STOP["STOP 재전송<br/>ACK 전 50 ms 간격, 그 뒤 1 s 간격"]
    L --> BLOCK["GuardedLink: STOP · PING · VER 외 모든 명령 차단"]
```

<p align="center"><sub>그림 3-3. 비상정지 구조. 서보 전원을 물리적으로 끊는 것은 접점 ①입니다. 감시 배선(접점 ②)은 버튼 눌림 · 단선을 0.1 초 안에 소프트웨어 정지로 바꿉니다.</sub></p>

| 층 | 무엇을 하는가 | 응답 |
|---|---|---|
| ① 하드웨어 | NC 접점이 서보 전원(+)에 직렬로 들어감. 배선이 끊겨도 전원이 끊김(fail-safe) | 즉시 |
| ② 감지 | 20 ms 주기(50 Hz)로 회로를 검사합니다. **2번 연속 이상**(눌림 · 단선 · 고착 · 어댑터 · GPIO 없음)이면 정지 잠금. 한 번 튀는 잡음은 무시 | **0.1 s 안** (테스트로 확인) |
| ③ 소프트웨어 잠금 | `STOP` 을 `ACK` 가 올 때까지 반복, micro:bit 재부팅 · 재연결 때 다시 보냄. 정지 중에는 `STOP` · `PING` · `VER` 만 통과. 감시 스레드가 0.8 초 넘게 멈춰도 정지 | — |

**감시 배선 세 가지** (하나만 씁니다. 섞으면 핀이 망가질 수 있습니다):

| 방식 | 실행 옵션 | 배선 | 판정 |
|---|---|---|---|
| **라즈베리 파이 GND 방식** (팀 배선) | `--estop-gpio-input 17` | 버튼 **C → GND (물리 6번)**, **NC → GPIO17 (물리 11번)**, NO는 비움. 내부 풀업 사용 | LOW = 풀림, **HIGH = 눌림 · 단선 → 정지**. 등록 없이 바로 감시 |
| 라즈베리 파이 루프 방식 | `--estop-gpio 17,27` | GPIO17 (물리 11번) → 1 kΩ → 버튼 C, NC → GPIO27 (물리 13번), 내부 풀다운 | 출력을 무작위로 바꾸고 입력이 따라오는지 확인(신호선 고착까지 잡음). GPIO17이 GND에 묶여 있으면(GND 방식 배선) 출력하지 않고 '회로 이상' |
| USB-시리얼 어댑터 (옵션 없음) | — | 출력선 RTS/DTR ↔ NC ↔ 입력선 CTS/DSR/DCD/RI | 루프 방식과 같은 능동 검사. [스위치 등록]으로 선 조합을 찾음 |

- GPIO 접점은 **소프트웨어 정지 신호**입니다. 서보 전원(7.4 V)과 같은 접점을 쓰지 마십시오. 7.4 V가 GPIO에 들어가면 파이가 망가집니다.
- GPIO 옵션으로 실행했는데 GPIO를 쓸 수 없으면(파이가 아님 · `gpiozero` · `lgpio` 없음) 대시보드를 띄우지 않고 이유와 해결 방법을 출력한 뒤 끝납니다(종료 코드 2). 파이에서는 `python3 -m venv --system-site-packages .venv` 로 가상환경을 만들거나 `.venv/bin/pip install gpiozero lgpio` 를 실행하십시오.
- GND 방식은 핀 하나를 읽기만 하므로, 신호선이 GND에 닿는 고장(늘 LOW)은 '풀림'과 구별하지 못합니다.
- `--mock` 과 GPIO 옵션을 함께 쓰면 로봇만 모의이고 버튼은 실제 GPIO를 읽습니다(설정은 저장하지 않음).

**시작 직후.** 스위치를 한 번 '풀림 · 정상'으로 확인하기 전까지는 정지 창을 띄우지 않지만, 로봇 동작 명령은 모두 막습니다. 버튼이 눌린 채 시작했다가 풀어도 로봇은 스스로 움직이지 않고, 첫 요청 때 `OPEN` 대신 `HOME` 을 보냅니다.

**해제 조건**은 세 가지가 모두 맞아야 합니다. 버튼이 풀림 + 회로가 0.5 초 동안 계속 정상 + 작업자가 화면에서 해제를 누름. 버튼을 풀기만 해서는 로봇이 움직이지 않습니다.

**스위치 등록.** 어느 어댑터의 어느 선 조합이 비상정지인지 프로그램이 직접 찾습니다. 버튼이 풀린 상태에서 신호가 12번 연속 되돌아오는 회로를 찾고, 버튼을 누르면 열리는지, 풀면 다시 닫히는지 확인합니다. 어댑터의 USB 정보(VID · PID · 일련번호 · 꽂은 위치)를 저장하므로 COM 번호가 바뀌어도 찾습니다.

---

## 4. 사용한 모델의 사양

### 4.1 시각-언어 모델: Gemma 3 4B

| 항목 | 값 | 출처 |
|---|---|---|
| 모델 | Gemma 3 4B IT (instruction-tuned), Google DeepMind, 2025-03-12 공개 | [1] |
| 논문 | Gemma Team, *Gemma 3 Technical Report*, arXiv:2503.19786 (2025) | [1] |
| 파라미터 | 비전 인코더 417 M + 임베딩 675 M + 비임베딩 3,209 M ≈ **4.3 B** | [1] Table 1 |
| 비전 인코더 | SigLIP 400 M 변형, 입력 896×896, 이미지 1장 = **256 토큰**. 추론 시 Pan & Scan(큰 사진을 같은 크기 조각으로 나눔) 선택 가능 | [1] |
| 언어 모델 구조 | 디코더 34층, 은닉 2,560, FFN 10,240, 쿼리 헤드 8 / KV 헤드 4 (GQA), 헤드 차원 256 | [1], [2] (GGUF 메타데이터) |
| 어텐션 | 지역 5 : 전역 1 층을 번갈아 배치, 지역 층 슬라이딩 윈도 1,024 토큰. Gemma 2의 soft-capping 대신 QK-norm, RMSNorm(pre · post) | [1] |
| 위치 부호화 | RoPE, 기저 주파수 지역 층 10 k · 전역 층 1 M | [1] |
| 문맥 길이 | **128 K 토큰** (출력 최대 8,192) | [1], [3] |
| 토크나이저 | SentencePiece (숫자 분리 · 공백 보존 · 바이트 수준). 어휘 약 262 k (보고서 본문 262 k, 표 1은 256 k로 표기) | [1] |
| 학습 | 4 T 토큰, 큰 모델로부터 지식 증류(토큰마다 교사 확률로 256개 로짓 샘플) | [1] |
| 언어 | 140개 이상 언어 사전학습 | [3] |
| 라이선스 | Gemma Terms of Use (+ 금지 사용 정책) | [4] |

**보고된 멀티모달 성능(4B IT, Pan & Scan 적용)** [1] Table 16: MMMU 48.8 · DocVQA 75.8 · InfoVQA 50.0 · TextVQA 57.8 · AI2D 74.8 · ChartQA 68.8 · VQAv2 62.4 · MathVista 50.0.

**이 프로젝트에서 쓰는 배포본과 추론 설정.**

| 항목 | 값 |
|---|---|
| 실행기 | Ollama 0.40.19 (로컬 REST `http://127.0.0.1:11434/api/chat`). Windows에서는 `localhost` 대신 `127.0.0.1` 을 써야 IPv6 지연(약 2 초)이 없음 |
| 모델 태그 | `gemma3:4b` · digest `68ceab7e468a` · GGUF · **Q4_K_M** 양자화 · 파일 3.35 GB (3,350,272,403 B) · Ollama 표기 파라미터 3.9 B |
| Ollama 보고 사양 | context_length 131,072 · embedding_length 2,560 · capabilities: completion, vision |
| 디코딩 | `temperature: 0`, `stream: false` |
| 출력 형식 | JSON 스키마를 `format` 에 넣어 강제 (Ollama structured outputs, v0.5.0부터) [5] |
| 이미지 입력 | 손 영역을 잘라 긴 변 ≤ 1024 px, JPEG 품질 90, base64 |
| 시간 제한 | 문장 20 s · 사진 60 s (팀원 `ask_vlm` 자체 제한 300 s) |
| 상태 감시 | 10 초마다 `/api/tags` 로 모델 유무 확인 → 연결되면 바로 워밍업 질의로 모델을 메모리에 올림 |

### 4.2 음성 인식: Whisper small + faster-whisper

| 항목 | 값 | 출처 |
|---|---|---|
| 모델 | OpenAI Whisper **small** (다국어) | [6] |
| 논문 | Radford et al., *Robust Speech Recognition via Large-Scale Weak Supervision*, arXiv:2212.04356 (2022) | [6] |
| 구조 | 인코더-디코더 트랜스포머, 인코더 · 디코더 각 **12층**, 폭 768, 헤드 12, **244 M 파라미터** | [6] Table 1 |
| 입력 | 16 kHz로 재표본화 → 80채널 로그 멜 스펙트로그램(창 25 ms, 간격 10 ms), 30 초 단위 | [6] |
| 학습 데이터 | 약 **680,000 시간**(약한 지도). 영어 음성 인식 438 k 시간 · 다국어 117 k 시간(96개 언어) · 번역 126 k 시간. **한국어 음성 인식 7,993 시간** | [6] Appendix E |
| 한국어 성능 (보고값) | FLEURS 한국어 **WER 19.6 %** (small) — tiny 36.1 · base 27.8 · medium 16.4 · large-v2 14.3 | [6] Table 13 |
| 토크나이저 | GPT-2 바이트 BPE + 다국어 토큰 (언어 토큰 99개) | [6] |
| 라이선스 | MIT (코드 · 가중치) | [7] |
| 실행기 | **faster-whisper 1.2.1** (CTranslate2 4.9.1로 다시 구현). 같은 정확도에서 openai/whisper보다 최대 4배 빠르고 메모리를 적게 씀 | [8] |
| 내려받는 모델 | `Systran/faster-whisper-small` (FP16 변환본, `model.bin` 484 MB, MIT) | [8] |
| 음성 구간 검출 | Silero VAD (ONNX, MIT; 기본 임계값 0.5, 2 초 넘는 무음 제거, 앞뒤 400 ms 여유) | [8], [9] |

**이 프로젝트에서 쓰는 설정**(팀원 `vlm_go/vlm_go.py` `Voice` 그대로):

```python
WhisperModel("small", device="cpu", compute_type="int8")
model.transcribe(audio, language="ko", vad_filter=True, beam_size=5,
                 initial_prompt="빨간 공, 파란 컵, 볼트, 너트, 영상에 있으면 인식해줘")
```

| 항목 | 값 |
|---|---|
| 녹음 | `sounddevice`, 16 kHz · 모노 · float32 · **4 초** 고정 |
| 장치 · 정밀도 | CPU, int8 양자화 (GPU가 없는 MacBook에서도 같은 설정) |
| 디코딩 | 언어 고정 `ko`, 빔 서치 5, VAD 켬 |
| 초기 프롬프트 | 물건 이름을 잘 알아듣도록 어휘 힌트를 줌 |
| 내려받기 | 처음 한 번 약 0.5 GB. `setup_mac.command` 가 설치 때 미리 받아 둠(실행 중 인터넷 불필요) |

---

## 5. 실험

모든 실험은 **실제 대시보드와 같은 코드 경로**(`VlmBridge.ask_team_color`, `VlmBridge.interpret`, `vlm_go.Voice.listen`)를 그대로 불러서 쟀습니다. 스크립트와 원자료는 [`docs/bench/`](docs/bench)에 있고 다시 돌릴 수 있습니다.

```bash
python docs/bench/bench_vlm.py      # 실험 1 · 2 → docs/bench/results/vlm.json
python docs/bench/bench_stt.py      # 실험 3 (Windows) → docs/bench/results/stt.json
python docs/bench/make_figures.py   # 그림 → docs/images/fig_*.png
```

### 5.1 실험 환경

| 항목 | 값 |
|---|---|
| 날짜 | 2026-12-04 |
| PC | Windows 11 (10.0.26300), AMD Ryzen 5 7500F (6코어), NVIDIA GeForce RTX 4060, RAM 32 GB |
| 소프트웨어 | Python 3.14.8, OpenCV 4.10+, Ollama 0.40.19, faster-whisper 1.2.1, CTranslate2 4.9.1 |
| VLM | `gemma3:4b` (Q4_K_M, digest `68ceab7e468a`), GPU 추론 |
| 음성 | Whisper small, CPU int8 |

### 5.2 손 위 공 색 판정

**데이터.** 대시보드가 VLM에 보내는 손 영역 사진(약 600×470)을 흉내 낸 **합성 사진**을 만들었습니다. 배경 5종, 흰 플라스틱 손 모양, 음영과 그림자가 있는 공(반지름 45–75 px, 위치 · 밝기 무작위), 센서 잡음을 넣었습니다. 빨강 · 파랑 · 초록 · 빈 손 각 10장, 모두 40장입니다(난수 시드 고정).

| 빨간 공 | 파란 공 | 초록 공 | 빈 손 |
|---|---|---|---|
| ![](docs/bench/samples/synth_red.jpg) | ![](docs/bench/samples/synth_blue.jpg) | ![](docs/bench/samples/synth_green.jpg) | ![](docs/bench/samples/synth_empty.jpg) |

![그림 5. 혼동 행렬](docs/images/fig_vlm_confusion.png)

**결과.** 40장 모두 맞혔습니다. 세 질의가 동시에 참인 '애매'와 응답 없음은 한 번도 없었고, 빈 손 10장에서는 세 질의가 모두 거짓이었습니다(거짓 양성 0).

![그림 6. VLM 응답 시간](docs/images/fig_vlm_latency.png)

| 측정 | 중앙값 | 범위 | 설명 |
|---|---:|---:|---|
| 색 판정 1건 (새 사진, 질의 3회) | **1.48 s** | 1.45 – 1.52 s | 쥐기까지 기다리는 실제 시간. 질의 1회 ≈ 0.49 s |
| 같은 사진 재질의 | 0.15 s | 0.13 – 0.16 s | 사진 인코딩 결과를 Ollama가 다시 씀 |
| 모델을 내린 뒤 첫 질의 | 2.79 s | 2.79 – 4.77 s | `keep_alive: 0` 으로 내린 직후 (디스크 캐시 있음) |

> 이전 기록(2026-11-26, 같은 PC): PC를 켠 뒤 **첫 적재는 65 s** 가 걸렸습니다. 그래서 프로그램은 Ollama 연결을 확인하자마자 워밍업 질의를 보내 모델을 미리 올립니다. Ollama는 기본적으로 마지막 사용 후 5분 동안 모델을 메모리에 둡니다[10].

### 5.3 요청 문장 해석

**데이터.** 30개 문장을 7종류로 나눴습니다([`docs/bench/request_cases_color.csv`](docs/bench/request_cases_color.csv)): 직접 표현 6 · 영어 3 · 띄어쓰기 없음 2 · 비유 8("사과 색 공", "바다 색 공") · 부정 3("빨간 공 말고 파란 공") · 오타 2 · 거절해야 하는 문장 6("공 줘", "노란 공", "두 가지 동시", "렌치 가져와").

![그림 7. 요청 해석 정답률](docs/images/fig_request.png)

| 방법 | 정답 | 시간 |
|---|---:|---|
| 단어 규칙만 (`parse_request`) | 21 / 30 (70 %) | < 1 ms |
| 규칙 전처리 + VLM (`interpret`) | **29 / 30 (97 %)** | VLM을 부른 27건 중앙값 0.59 s (최대 0.81 s) |

- VLM은 단어 규칙이 못 푸는 **비유 8개를 모두** 맞혔고, 오타 "빨깐 공"도 풀었습니다.
- **틀린 1건:** "렌치 가져와"(정답: 모름)를 VLM이 **빨간 공**으로 답했습니다. 공과 무관한 물건 요청을 거절하지 못한 경우입니다. 단어 규칙은 이 문장을 맞게 거절했습니다. 실제로는 로봇이 손을 펴고 기다릴 뿐이고, 화면에 해석 결과("빨간 공을 받겠습니다")가 보이므로 작업자가 [리셋]할 수 있습니다.
- "공 줘", "아무거나", "빨간 공이랑 파란 공"은 VLM을 부르기 전에 규칙 거름망(3.2)이 처리했습니다.

### 5.4 음성 인식

**데이터.** 요청 문장 15개(세 색 × 다섯 가지 말투, 부정 표현 포함)를 Windows 한국어 합성 음성(Microsoft Heami)으로 16 kHz 모노 음성 파일로 만들고, 백색 잡음을 섞어 **깨끗함 · SNR 10 dB · SNR 0 dB** 세 단계로 만들었습니다(모두 45개). 각 파일을 `Voice.listen()` 에 넣어 글자로 바꾼 뒤, 띄어쓰기와 문장부호를 뺀 **글자 오류율(CER)** 과, 바뀐 글자를 단어 규칙에 넣었을 때 **요청한 색이 맞는 비율**을 쟀습니다.

![그림 8. 음성 인식](docs/images/fig_stt.png)

| 조건 | CER (평균) | 요청 색 정답 | 변환 시간 (중앙값) |
|---|---:|---:|---:|
| 깨끗함 | **9.4 %** | **15 / 15** | 1.06 s |
| SNR 10 dB | 38.6 % | 12 / 15 | 1.06 s |
| SNR 0 dB | 86.9 % | 6 / 15 | 1.11 s |

- 깨끗한 음성에서는 **요청한 색을 모두** 알아들었습니다. 남은 글자 오류는 대부분 "좀 → 총"("빨간 공총줄래"), "빨강 → 빨간"처럼 색 판단에는 영향이 없는 것이었습니다.
- 모델 적재 1.48 s, 4 초 음성 변환은 CPU(int8)에서 약 1.1 s입니다. 녹음 4 초를 더하면 [말하기]부터 해석까지 약 5 초입니다.
- **잡음이 크면 두 가지 오류가 나타났습니다.** ① Whisper가 없는 말을 지어냄(환각): "구독과 좋아요 부탁드려요". ② 초기 프롬프트(`"빨간 공, 파란 컵, 볼트, 너트, …"`)가 그대로 출력됨: "빨간 공, 파란 컵, 볼트". ②는 색이 두 가지로 읽혀 해석기가 **거절**하므로 잘못 움직이지는 않지만, 프롬프트에 예전 물건 이름(컵 · 볼트 · 너트)이 남아 있다는 뜻입니다([7장](#7-한계와-향후-과제)).

> 합성 음성은 발음이 또렷하고 일정해서 사람 목소리보다 쉽습니다. 위 수치는 실제 사용 정확도의 **상한에 가깝다**고 보아야 합니다. 비교를 위해, 논문이 보고한 Whisper small의 FLEURS 한국어 WER은 19.6 %입니다[6].

### 5.5 이전 실물 시험 기록

| 날짜 | 내용 | 결과 |
|---|---|---|
| 2026-11 | 실물 공 · 웹캠, **이전 방식**(요청한 색 하나만 묻는 단일 질의) | 12 / 13 |
| 2026-11-24 | `vlm_go.py` 단독: 글자 · 음성 입력, micro:bit 자동 탐색, 실제 로봇 `GO` | 모두 통과 (음성 변환 1.4 s) |
| 2026-12-03 | 자동 쥐기 수정 후: 감지 기준 2.5 % → 0.4 %, VLM '없음' 3회 연속일 때만 배경 다시 찍기 | 공을 올리면 VLM 질의가 시작됨을 확인 |

---

## 6. 대시보드

브라우저에서 `http://127.0.0.1:8090` 이 자동으로 열립니다. 시연용 MacBook Air 15의 전체 화면(1440×900, `F` 키)에 맞춘 배치입니다.

| 대기 | 공을 기다리는 중 (빨간 공 요청 후) |
|---|---|
| ![대기](docs/images/dashboard_idle.png) | ![받기](docs/images/dashboard_receive.png) |

<p align="center"><sub>그림 9. 대시보드. 로봇 · 카메라 없이 모의 모드(<code>--mock</code>)로 찍은 화면입니다. 실제로는 카메라 칸에 손바닥 영상과 공 표시가 나옵니다.</sub></p>

| 위치 | 내용 |
|---|---|
| 맨 위 줄 | 완료 횟수 · 성공률 · 평균 시간, 로봇(연결된 USB 장치 이름) · 카메라 · 비상정지 연결 상태, [전체 화면], [로그 · 설정] |
| 왼쪽 **현재 상태** | 단계 막대, 3D 손(실물 자세를 따라 움직임, 손 영역에 보인 공도 표시), 공을 올릴 자리 안내 |
| 왼쪽 가운데 | **[비상 정지]**, 신호등(정지 · 정상), **[리셋]** |
| 오른쪽 **카메라** | 손바닥 영상(MJPEG), 공 위치와 VLM이 붙인 색 이름. [+ 카메라 추가]에서 미리보기를 보고 고름 |
| 오른쪽 아래 | 요청 입력창, **[말하기]**, **[가져오기]**, 빠른 버튼(빨간 · 파란 · 초록 공 줘), VLM 한 줄 답 |
| 왼쪽 아래 **연결** | 음성 · CAM 1 · PC · VLM · 로봇 손 · 비상정지 연결 그림 (빨간 점선 = 끊김) |

---

## 7. 한계와 향후 과제

| 한계 | 영향 | 다음 할 일 |
|---|---|---|
| 색 판정 정확도를 **합성 사진**으로만 잼 | 실제 조명 · 반사 · 그림자 · 손가락 가림에서 정확도가 다를 수 있음 | 실물 공 · 웹캠 사진을 색마다 모아 `bench_vlm.py` 로 다시 측정 |
| 음성 인식을 **합성 음성**으로만 잼 | 사람 목소리 · 실내 소음 · 노트북 마이크에서 더 낮을 수 있음 | 녹음 파일(`runs/vlm_go/*.wav`)에 정답 문장을 붙여 측정 |
| 질의 3회로 색 판정 1건 ≈ 1.5 s | GPU 없는 PC에서는 수 초 – 수십 초 | 요청한 색을 먼저 묻고, 참일 때만 나머지를 묻는 방식 검토 |
| VLM이 공과 무관한 요청("렌치")을 색으로 답함 | 손을 펴고 기다리는 헛동작 | 해석 단계에 "공과 관련 있는가" 검사 추가 |
| 음성 초기 프롬프트에 예전 물건 이름(파란 컵 · 볼트 · 너트)이 남아 있음 | 잡음이 크면 프롬프트 문장이 그대로 받아써짐(5.4) | 팀원과 상의해 `STT_HINT` 를 "빨간 공, 파란 공, 초록 공 줘"로 바꾸기 |
| GND 방식 GPIO 감시는 핀 하나만 읽음 | 신호선이 GND에 닿는 고장은 '풀림'과 구별하지 못함 | 고착까지 잡아야 하면 루프 방식(`--estop-gpio 17,27`) 사용 |
| 손 영역이 화면 가운데 고정 사각형 | 카메라 위치가 바뀌면 다시 맞춰야 함 | 카메라 받침 고정 |

---

## 8. 설치와 실행

### 8.1 준비물

| 구분 | 내용 |
|---|---|
| 컴퓨터 | Windows 10/11 또는 macOS (Apple Silicon 권장), **Python 3.10 이상** |
| 로봇 | 로봇 손 + micro:bit (USB 케이블), 서보 전원 어댑터 |
| 카메라 | USB 웹캠 1대 — 로봇 손바닥이 화면 가운데에 오도록 고정 |
| VLM (권장) | [Ollama](https://ollama.com/download) + `gemma3:4b` (약 3.3 GB). 없으면 단어 규칙 · 색 규칙으로 동작 |
| 음성 (선택) | 마이크, `faster-whisper` · `sounddevice` (Whisper small 약 0.5 GB) |
| 공 | 빨간 공 · 파란 공 · 초록 공 |
| 비상정지 (선택) | NC 접점 2개짜리 버튼 + 라즈베리 파이(GPIO17) 또는 USB-시리얼 어댑터 ([3.8](#38-안전-3중-비상정지)) |

### 8.2 코드 받기

```bash
git clone https://github.com/exsaeculisinsaecula/ai-hand.git
cd ai-hand
```

### 8.3 Windows

| 순서 | 할 일 |
|---|---|
| 1 | [python.org](https://www.python.org/downloads/)에서 Python 3.10 이상 설치 (**Add python.exe to PATH** 체크) |
| 2 | `setup_windows.bat` 두 번 클릭 — 처음 한 번만 (`.venv` 를 만들고 패키지 설치) |
| 3 | (VLM) 명령창에서 `winget install Ollama.Ollama` → `ollama pull gemma3:4b` |
| 4 | (음성) `.venv\Scripts\python.exe -m pip install -r vlm_go\requirements-voice.txt` |
| 5 | micro:bit · 웹캠을 꽂고 **`run_windows.bat`** 두 번 클릭 → 대시보드가 열림 |

### 8.4 macOS

| 순서 | 할 일 |
|---|---|
| 1 | Python 3.10 이상 설치 (맥 기본 3.9는 안 됨): [python.org](https://www.python.org/downloads/macos/) 또는 `brew install python@3.12` |
| 2 | (VLM) [Ollama](https://ollama.com/download) 앱 설치 |
| 3 | `setup_mac.command` 두 번 클릭 — 처음 한 번만 (패키지 · 음성 모델 · `gemma3:4b` 까지 설치) |
| 4 | micro:bit · 웹캠을 꽂고 **`run_mac.command`** 두 번 클릭 (Ollama 앱이 꺼져 있으면 켜 줌) |
| 5 | 처음 실행할 때 카메라 · 마이크 권한 창에서 **[허용]** |

> **시연 전에 미리 설치하십시오.** `setup_mac.command` 는 VLM(약 3.3 GB) · 음성 모델(약 0.5 GB) · 패키지(약 1 GB)를 내려받습니다. 설치가 끝나면 **실행 중에는 인터넷이 없어도 됩니다.**
> 카메라 · 마이크 권한은 브라우저가 아니라 **터미널**에 한 번 허용합니다. 실행하는 동안 화면이 잠들지 않습니다(`caffeinate`). 끝내려면 터미널에서 `Ctrl+C`.
> 두 번 클릭이 막히면 터미널에서 `bash setup_mac.command` / `bash run_mac.command` 로 실행하십시오.

### 8.5 라즈베리 파이 (GPIO 비상정지)

배선은 **파이와 AIHand 전원을 모두 끈 뒤** 합니다.

| 비상정지 버튼 단자 | 라즈베리 파이 40핀 |
|---|---|
| C (공통) | **GND — 물리 6번** |
| NC (평상시 닫힘) | **GPIO17 — 물리 11번** (내부 풀업, 저항 불필요) |
| NO | 연결 안 함 |

```bash
python3 -m venv --system-site-packages .venv     # 파이 OS 의 gpiozero · lgpio 를 가상환경에서 쓰기 위해
.venv/bin/pip install -r requirements.txt
.venv/bin/python handover_app.py --estop-gpio-input 17
# 로봇 없이 버튼만 시험: .venv/bin/python handover_app.py --mock --no-vlm --estop-gpio-input 17
```

시작하면 기록에 `비상정지 감시: 라즈베리 파이 GPIO GND 방식 — 버튼 C → GND(물리 6번 등), NC → GPIO17(물리 11번) …` 이 나오고, 맨 위 **비상정지** 칸이 '연결됨'이 됩니다. 버튼을 누르면 0.1 초 안에 정지 창이 뜹니다.

### 8.6 로봇 없이 화면만 보기

```bash
run_windows.bat --mock          # Windows
bash run_mac.command --mock     # macOS
```

### 8.7 자동으로 되는 것

- **micro:bit:** 포트를 자동으로 찾고, 펌웨어 버전이 다르면 `vlm_go/microbit_go.py` 를 자동 설치합니다. 빠졌다 다시 꽂으면 다시 연결합니다.
- **VLM:** Ollama가 켜져 있으면 자동으로 붙고 모델을 미리 올립니다. 꺼져 있으면 기다리지 않고 규칙으로 동작하며, 실행 중에 켜도 10 초 안에 붙습니다.
- **설정:** `data/` 폴더가 처음 실행 때 만들어집니다(손 영역 · 내려놓기 각도 · 카메라 선택 · 비상정지 등록).

---

## 9. 사용 방법

1. 서보 전원 어댑터를 켭니다. 대시보드 맨 위의 **로봇** 칸이 초록이면 연결된 것입니다.
2. 카메라 칸에서 손바닥이 사각형(손 영역) 안에 들어오는지 확인합니다. 카메라가 없으면 **[+ 카메라 추가]** 로 고릅니다.
3. 입력창에 `빨간 공 줘` 를 입력하고 **[가져오기]** — 또는 **[말하기]** 를 누르고 4 초 안에 말합니다. 빠른 버튼도 됩니다.
4. 로봇 손이 펴지면 **요청한 공을 손바닥에 올리고 손을 뺍니다.**
5. 맞는 공이면 쥐고 → 내려놓고 → 돌아옵니다. 다른 공이면 손목을 흔듭니다(NG). 공을 치우고 맞는 공을 올리십시오.

| 조작 | 방법 |
|---|---|
| 멈추기 | **[비상 정지]** · `Space` 키 · micro:bit **A+B** 동시 · 물리 비상정지 버튼 |
| 정지 해제 | 버튼을 돌려 풀고 → 화면에서 해제 (풀기만 해서는 움직이지 않음) |
| 비상정지 버튼 (라즈베리 파이) | `--estop-gpio-input 17` 로 실행하면 등록 없이 바로 감시 |
| 비상정지 버튼 (USB 어댑터) | 맨 위 **비상정지** 칸 → **[스위치 등록]** (찾기 → 누르기 → 풀기). 다음 실행부터 자동 |
| 하던 작업 취소 · 처음 상태로 | **[리셋]** (신호등 아래) |
| 전체 화면 | `F` 키 또는 맨 위 **[전체 화면]** |
| 내려놓기 각도 · 로그 | 맨 위 **[로그 · 설정]** |

---

## 10. 실행 옵션 · 문제 해결 · 테스트

### 10.1 실행 옵션

`run_windows.bat` / `run_mac.command` 뒤에 붙입니다. 예: `run_windows.bat --port COM5`

| 옵션 | 설명 |
|---|---|
| `--mock` | 로봇 없이 모의 micro:bit · 가상 비상정지 버튼으로 실행 (GPIO 옵션과 함께 쓰면 버튼은 실제 GPIO) |
| `--estop-gpio-input 17` | 라즈베리 파이 GPIO 비상정지, **GND 방식**: 버튼 C → GND(물리 6번), NC → GPIO17(물리 11번). LOW = 풀림, HIGH = 눌림 · 단선 → 정지 |
| `--estop-gpio 17,27` | 라즈베리 파이 GPIO 비상정지, 루프 방식: GPIO17 → 1 kΩ → C, NC → GPIO27 |
| `--port COM5` · `--port /dev/cu.usbmodemXXXX` | micro:bit 포트 직접 지정 (생략하면 자동 탐색) |
| `--camera 1` | 처음 열 카메라 번호 (생략하면 마지막으로 고른 카메라) |
| `--no-vlm` | VLM을 끄고 단어 규칙 · 색 규칙만 사용 |
| `--vlm-model gemma3:4b` · `--vlm-url http://127.0.0.1:11434` | 사용할 Ollama 모델 · 주소 |
| `--vlm-verify-below 1.0` | 손 위 VLM 확인: 1 = 항상(기본), 0 = 끔(색 규칙만) |
| `--http-port 8090` · `--no-browser` | 대시보드 포트 · 브라우저 자동 열기 끄기 |
| `--model 경로.pt` · `--conf 0.35` | red/blue/green 클래스 YOLO 모델을 쓸 때만 |

### 10.2 문제 해결

| 증상 | 해결 |
|---|---|
| 로봇 칸이 "연결 끊김" | micro:bit USB 케이블을 확인하십시오. MakeCode · 시리얼 모니터 등 포트를 쓰는 프로그램을 끄십시오. |
| 연결은 됐는데 손이 안 움직임 | 서보 전원 어댑터가 켜져 있는지, 비상정지 버튼이 풀려 있는지 확인하십시오. |
| 카메라 칸이 "카메라 꺼짐" | **[+ 카메라 추가]** 에서 미리보기를 보고 고르십시오. macOS는 카메라 권한을 확인하십시오. |
| VLM 꺼짐 | Ollama를 켜고 `ollama pull gemma3:4b` 를 실행하십시오. 꺼져 있어도 색 규칙으로 동작합니다. |
| 첫 판정이 매우 느림 | 모델을 처음 메모리에 올리는 중입니다(첫 적재 최대 1분). 시연 전에 한 번 요청해 두십시오. |
| 공을 올려도 쥐지 않음 | 공이 손 영역(사각형) 안에 있는지, 손을 뺐는지 확인하십시오. 그래도 안 되면 **[리셋]** 후 다시 요청하십시오. |
| [말하기]가 안 됨 | `pip install -r vlm_go/requirements-voice.txt` 로 음성 패키지를 설치하십시오. macOS는 마이크 권한도 확인하십시오. |
| macOS에서 "Python 3.10 이상이 없습니다" | python.org 또는 Homebrew로 Python 3.12를 설치한 뒤 `setup_mac.command` 를 다시 실행하십시오. |

### 10.3 테스트

```bash
python -m unittest discover -s tests
```

로봇 · 카메라 · Ollama 없이 실행됩니다. **163개**(팀 YOLO 시험 사진이 없으면 2개 건너뜀).

| 파일 | 개수 | 확인하는 것 |
|---|---:|---|
| `tests/test_handover.py` | 42 | 상태 머신 전 과정, NG 뒤 재판정 보류, 취소 · 리셋 · 정지, 명령 시간 초과 |
| `tests/test_vlm_bridge.py` | 43 | 요청 해석 · 거름망, 세 색 질의 결과 처리(애매 · 없음 · 응답 없음), 팀원 코드가 바뀌지 않았는지 |
| `tests/test_estop.py` | 59 | 눌림 0.1 s 안 정지 · 단선 · 어댑터 분리 · 고착 · 잡음 · 재부팅 · 재연결 · 스위치 등록 · GPIO GND · 루프 방식 · GPIO 없는 PC |
| `tests/test_startup_checks.py` | 7 | 시작 직후 스위치 확인 전 동작(자동 HOME 미루기, 막힌 요청 되돌리기) |
| `tests/test_camera_select.py` | 12 | 카메라 찾기 · 바꾸기 · 끄기, 같은 카메라 두 번 열기 방지 |

---

## 11. 폴더 구조

```
ai-hand/
├── handover_app.py          서버: 카메라 · 인식 · 로봇 연결 · 대시보드 (http://127.0.0.1:8090)
├── index.html               대시보드 화면
├── controller/
│   ├── handover.py          받기 작업 상태 머신 (대기 → 요청 → 받기 → 확인 → 잡기 → 내려놓기 → 복귀)
│   └── estop.py             비상정지 감시 (GPIO · USB 어댑터) · 정지 잠금 · 스위치 등록
├── vision/
│   ├── parts.py             화면 변화 감지 · HSV 색 규칙 · 단어 규칙
│   └── vlm_bridge.py        VLM(Ollama) 연결: 요청 해석 · 세 색 질의 · 관찰
├── vlm_go/                  팀원 코드 — 고치지 않고 그대로 씀
│   ├── vlm_go.py            ask_vlm (공 판정) · Voice (Whisper 음성 인식)
│   └── microbit_go.py       micro:bit 펌웨어 5-go (자동 설치됨)
├── sim/                     대시보드의 3D 손 그림
├── models/                  팀 YOLO (볼트 · 너트용, 공에는 쓰지 않음)
├── tests/                   자동 테스트 163개
├── docs/
│   ├── HANDOFF.md           인수인계 메모 (바뀐 과정 기록)
│   ├── bench/               실험 스크립트 · 문장 목록 · 결과 JSON · 합성 사진
│   └── images/              README 그림
├── vlm_eval.py              (예전 볼트 · 너트용 측정 도구 — 공 측정은 docs/bench/)
├── setup_windows.bat · run_windows.bat     Windows 설치 · 실행
├── setup_mac.command · run_mac.command     macOS 설치 · 실행
└── requirements.txt
```

실행하면 생기는 폴더(GitHub에는 올리지 않음): `.venv/`(패키지), `data/`(설정), `logs/` · `runs/`(실행 기록 · 녹음).

---

## 12. 참고 문헌

1. Gemma Team, Google DeepMind. **Gemma 3 Technical Report.** arXiv:2503.19786, 2025. <https://arxiv.org/abs/2503.19786>
2. Ollama. **gemma3 model library (tags, GGUF metadata).** <https://ollama.com/library/gemma3>
3. Google. **Gemma 3 model card** (`google/gemma-3-4b-it`). <https://huggingface.co/google/gemma-3-4b-it>, <https://gemma.ai/models/gemma-3/>
4. Google. **Gemma Terms of Use.** <https://gemma.ai/resources/terms/>
5. Ollama. **Structured outputs** (v0.5.0, 2024-12). <https://docs.ollama.com/capabilities/structured-outputs>, <https://ollama.com/blog/structured-outputs>
6. A. Radford, J. W. Kim, T. Xu, G. Brockman, C. McLeavey, I. Sutskever. **Robust Speech Recognition via Large-Scale Weak Supervision.** arXiv:2212.04356, 2022. <https://arxiv.org/abs/2212.04356>
7. OpenAI. **whisper** (MIT License). <https://github.com/openai/whisper>
8. SYSTRAN. **faster-whisper: Faster Whisper transcription with CTranslate2.** <https://github.com/SYSTRAN/faster-whisper>, <https://huggingface.co/Systran/faster-whisper-small>
9. Silero Team. **Silero VAD.** <https://github.com/snakers4/silero-vad>
10. Ollama. **FAQ — How do I keep a model loaded in memory?** <https://docs.ollama.com/faq>
11. 팀원 저장소. **vlm-go** (`vlm_go.py`, `microbit_go.py`). <https://github.com/jihustar12-design/vlm-go>

자세한 변경 과정은 [`docs/HANDOFF.md`](docs/HANDOFF.md)에 있습니다.
