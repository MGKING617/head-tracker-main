# Head Mouse for Mac

MacBook 내장 웹캠과 macOS Vision Framework로 머리 움직임을 마우스 입력으로 바꾸고, 음성·텍스트 자연어 명령으로 macOS를 제어합니다. 기본 에이전트는 로컬 Ollama의 `qwen3-vl:4b`이며 `화면 관찰 → 한 동작 → 화면 안정화 → 재관찰 → 완료 검증`을 반복합니다. 검색·앱 실행·URL 열기는 같은 의미 계획기가 검증된 빠른 도구를 선택하고, 나머지는 실제 현재 화면을 단계별로 조작합니다. `AGENT_BACKEND=openai`는 같은 입력·취소 경계에서 OpenAI computer tool을 선택하는 명시적 클라우드 옵션입니다. iPhone 연속성 카메라는 선택하지 않습니다.

## 설치

저장소 루트에서 깨끗한 가상환경을 만드세요. 다른 컴퓨터에서 복사된 `.venv`는 사용할 수 없습니다.

```bash
cd head-tracker-main
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

OpenCV는 4.x 범위를 사용합니다. 기존 환경에 OpenCV 5.x가 설치되어 있다면 다음 명령으로 다시 설치하세요.

```bash
python -m pip install --upgrade --force-reinstall "opencv-python>=4.9,<5"
```

### `objc` 모듈을 찾을 수 없다는 오류

오류의 이름은 보통 `obj`가 아니라 `objc`이며, 이 모듈은 PyObjC가 제공합니다. 시스템 Python으로 실행했거나 다른 컴퓨터에서 복사한 가상환경을 사용하면 `ModuleNotFoundError: No module named 'objc'`가 발생할 수 있습니다. 위 설치 절차로 만든 환경을 활성화한 뒤 다음처럼 확인하세요.

```bash
which python
python -c "import objc; print(objc.__file__)"
```

두 번째 명령이 실패하면 현재 활성화된 환경에서 다시 `python -m pip install -r requirements.txt`를 실행하세요.

## 실행

```bash
python head_mouse.py
```

정면을 유지하면 24개의 얼굴 프레임을 자동 보정한 뒤 바로 `마우스 제어`가
시작됩니다. 처음에 `R`을 누를 필요가 없습니다. 시작 안내가 필요할 때만
`python head_mouse.py --tutorial`을 사용하고, 실행 중에는 `H`로 안내를
열거나 닫습니다.

음성 입력을 사용하지 않거나 음성 도우미를 아직 빌드하지 않았다면 다음처럼 실행할 수 있습니다. 이 모드에서도 `Control+Option+T` 텍스트 명령과 화면 에이전트는 유지됩니다.

```bash
python head_mouse.py --no-voice
```

음성·텍스트 에이전트를 모두 끄고 머리 마우스만 실행:

```bash
AGENT_BACKEND=disabled python head_mouse.py --no-voice --no-screen-assistant
```

### 다른 Mac에 설치할 응용 프로그램

빌드된 앱은 Python과 필수 라이브러리를 포함합니다. 대상 Mac에 Python을
설치할 필요가 없습니다.

- 지원: Apple Silicon, macOS 14 이상
- 앱: `dist/Head Mouse.app`
- 배포 파일: `dist/Head-Mouse-Apple-Silicon.zip`
- 설치 이미지: `dist/Head-Mouse-Apple-Silicon.dmg`

DMG를 열고 `Head Mouse`를 `Applications`로 옮긴 뒤 실행합니다. 현재 빌드는
Developer ID가 없는 ad-hoc 서명이므로 다른 Mac의 첫 실행에서
`시스템 설정 → 개인정보 보호 및 보안 → 그래도 열기`가 필요합니다. 이어서
카메라, 손쉬운 사용, 입력 모니터링, 마이크·음성 인식 권한을 허용합니다.
화면 에이전트를 사용할 때는 화면 기록도 허용합니다.

로컬 Ollama와 모델은 앱에 포함되지 않습니다. 설치되지 않은 Mac에서는 머리
추적과 제한형 AX 명령만 동작합니다. 앱 설정은
`~/Library/Application Support/HeadMouse/.env`, 로그는
`~/Library/Logs/HeadMouse/app.log`에 저장됩니다.

빌드 및 다른 Mac 설치 절차는
[macOS 응용 프로그램 설치 안내](docs/macos_app_install.md)를 참고하세요.

### 로그인 후 `"Hey Dongwoo"`로 자동 실행

한 번만 자동 시작을 설치하면 이후에는 Terminal 명령이 필요 없습니다.

```bash
cd /Users/jang/Downloads/head-tracker-main
.venv/bin/python tools/manage_background_wake.py install
```

설치기는 `Head Mouse Voice`의 마이크·음성 인식 권한을 먼저 확인하고 현재
사용자의 macOS 로그인 세션에 LaunchAgent를 등록합니다.

```text
로그인
→ 카메라 없이 "Hey Dongwoo"만 백그라운드 대기
→ "Hey Dongwoo"
→ 헤드 마우스 실행·얼굴 보정
→ 오른쪽 위 "듣는 중"
→ 명령 말하기
```

앱이 닫힌 상태에서는 `"Hey Dongwoo"`와 명령을 한 호흡으로 말하지 않습니다.
앱이 열리고 `듣는 중`이 표시된 뒤 명령을 말합니다. 앱 실행 중에는 기존처럼
`"Hey Dongwoo"`를 말하면 바로 명령 듣기가 시작됩니다. 헤드 마우스를 종료하면
백그라운드 호출어 대기로 자동 복귀합니다.

상태 확인과 제거:

```bash
.venv/bin/python tools/manage_background_wake.py status
.venv/bin/python tools/manage_background_wake.py restart
.venv/bin/python tools/manage_background_wake.py uninstall
```

백그라운드 대기 중에는 macOS 주황색 마이크 표시가 보입니다. 음성 원문은
자동 시작 로그에 저장하지 않습니다. 프로젝트 폴더나 `.venv`를 옮기거나
다시 만들면 `install`을 다시 실행합니다.

## 자비스형 컴퓨터 에이전트

`AGENT_BACKEND`는 실행 경로를 명시적으로 선택합니다.

| 설정 | 동작 |
|---|---|
| 미설정 또는 `local` | 로컬 `qwen3-vl:4b` 반복 관찰·실행·검증. 기본값 |
| `openai` | OpenAI Responses computer tool 기반 반복 관찰·실행 |
| `disabled` | 일반 에이전트 끔. 기존 제한형 명령 실행기만 유지 |

어느 backend도 얼굴·음성·커서 루프를 교체하지 않습니다.

```text
"Hey Dongwoo" 호출 또는 Control+Option+T
→ 자연어 transcript를 한 번 제출
→ 백그라운드 ComputerAgentController
→ 목표·현재 화면·검증된 개인화 힌트로 다음 한 동작 계획
→ 실행 직전 화면·앱·창이 그대로인지 재확인
→ 검증된 macOS 입력 또는 검색·앱 실행 도구 한 번 실행
→ 변경 화면 재관찰, 실패 시 다른 경로로 재계획
→ 별도 완료 검증 뒤 종료
→ 완료·취소·오류 시 모든 입력 해제와 헤드 커서 복귀
```

에이전트 실행 중에는 헤드 커서 출력만 멈춥니다. 카메라와 얼굴 인식은 계속 실행되어 두 backend 모두 중지·취소 음성을 받을 수 있습니다. 위험 동작 확인 음성은 OpenAI backend가 확인 대기 상태일 때만 사용합니다.

### 기본 로컬 설정

코드 기본값은 설치 부담이 작은 `qwen3-vl:4b`입니다. 현재 M4 Max·36GB
컴퓨터는 프로젝트 `.env`에서 이미 설치된 `qwen3.6:latest`를 선택합니다.
이 모델은 36B MoE, vision·tools 지원 모델이며 8K context로 메모리 사용을
제한합니다. 24GB 미만 컴퓨터에서는 `qwen3-vl:8b-instruct` 또는 4B를
선택합니다.

```bash
ollama pull qwen3.6
python tools/configure_agent.py local
python -u head_mouse.py --doctor
python -u head_mouse.py
```

기본값을 바꿀 때만 프로젝트 루트의 예시 파일을 복사합니다. `.env`는 Git에서 제외됩니다.

```bash
cd /Users/jang/Downloads/head-tracker-main
cp -n .env.example .env
chmod 600 .env
```

로컬 설정:

```dotenv
AGENT_BACKEND=local
LOCAL_AGENT_URL=http://127.0.0.1:11434
LOCAL_AGENT_MODEL=qwen3.6:latest
LOCAL_AGENT_NUM_CTX=8192
LOCAL_AGENT_NUM_PREDICT=640
```

설정 파일을 직접 편집하지 않고 전환할 수도 있습니다.

```bash
# 현재 Mac의 품질 우선 로컬 설정
python tools/configure_agent.py local

# 현재 설정 확인. API 키 값은 출력하지 않음
python tools/configure_agent.py status

# OpenAI 전환. API 키는 터미널에서 숨김 입력
python tools/configure_agent.py openai

# 백그라운드 자동 실행에 즉시 반영
python tools/manage_background_wake.py restart
```

OpenAI를 직접 설정할 때는 다음을 사용합니다.

```dotenv
AGENT_BACKEND=openai
OPENAI_API_KEY=발급받은_API_키
OPENAI_MODEL=gpt-5.6
OPENAI_REASONING_EFFORT=high
```

OpenAI 모드에서는 현재 화면 이미지가 Responses API로 전송됩니다. API
키를 명령행 인수나 로그에 넣지 않습니다. 셸에 이미 정의된 환경변수는
`.env`보다 우선하지만, LaunchAgent는 터미널의 `export`를 상속하지
않으므로 백그라운드 사용에는 프로젝트 `.env` 설정이 필요합니다.

| 환경변수 | 기본값 | 의미 |
|---|---:|---|
| `AGENT_BACKEND` | `local` | `local`·`openai`·`disabled` |
| `LOCAL_AGENT_URL` | `http://127.0.0.1:11434` | loopback 전용 Ollama 주소 |
| `LOCAL_AGENT_MODEL` | `qwen3-vl:4b` | 로컬 vision 모델 |
| `LOCAL_AGENT_MIN_ACTION_CONFIDENCE` | `0.45` | 한 동작 실행 최소 신뢰도 |
| `LOCAL_AGENT_MIN_COMPLETION_CONFIDENCE` | `0.70` | 완료 검증 최소 신뢰도 |
| `LOCAL_AGENT_HISTORY_LIMIT` | `6` | planner에 전달할 최근 실행 결과 수 |
| `LOCAL_AGENT_UNCHANGED_LIMIT` | `2` | 같은 무반응 동작 차단 횟수 |
| `LOCAL_AGENT_NUM_CTX` | `8192` | Ollama context 길이. 큰 값은 메모리 증가 |
| `LOCAL_AGENT_NUM_PREDICT` | `640` | 로컬 단계당 최대 생성 토큰 |
| `OPENAI_MODEL` | `gpt-5.6` | Responses API 모델 |
| `OPENAI_REASONING_EFFORT` | `medium` | `none`·`low`·`medium`·`high`·`xhigh` |
| `MAX_AGENT_STEPS` | `25` | 작업당 최대 모델·도구 단계 |
| `MAX_AGENT_SECONDS` | `180` | 작업 전체 제한 시간 |
| `CAPTURE_MAX_WIDTH` | `1600` | 전송 이미지 최대 너비 |
| `CAPTURE_MAX_HEIGHT` | `1000` | 전송 이미지 최대 높이 |
| `AGENT_CONFIRMATION_SECONDS` | `30` | OpenAI 위험 동작 확인 제한 시간. local에서는 사용하지 않음 |
| `AGENT_REQUEST_TIMEOUT` | `60` | API 요청 제한 시간 |
| `AGENT_LOG_LEVEL` | `INFO` | `ERROR`·`WARNING`·`INFO`·`DEBUG` |
| `AGENT_LOG_PATH` | `logs/computer_agent.jsonl` | 에이전트 메타데이터 로그 |
| `AGENT_DRY_RUN` | `0` | `1`: 액션 검증만 하고 입력하지 않음 |
| `AGENT_COORDINATE_DIAGNOSTIC` | `0` | `1`: 변환 좌표를 개발 로그에 추가 |

정확한 진단·실행 순서:

```bash
cd /Users/jang/Downloads/head-tracker-main
source .venv/bin/activate
python -u head_mouse.py --doctor
python -u head_mouse.py
```

`--doctor`는 로컬 모드에서 Ollama와 모델의 vision 기능을, OpenAI 모드에서 API 키 존재와 SDK를 확인합니다. macOS 권한과 주 디스플레이 범위도 함께 확인합니다. OpenAI 키의 유효성·과금 상태·연결은 첫 실제 요청에서 확인됩니다.

`AGENT_BACKEND=openai`인데 `OPENAI_API_KEY`가 비어 있으면 카메라를 열기 전에 종료 코드 `2`로 실패합니다. 선택한 backend가 실패해도 다른 backend로 몰래 전환하거나 이미 실행된 동작을 다시 실행하지 않습니다. 제한형 기존 모드는 `AGENT_BACKEND=disabled`로 선택합니다.

API를 호출하지 않고 실제 macOS 캡처·입력 경계만 확인:

```bash
# 실제 주 화면 PNG와 Retina 좌표 메타데이터 확인 · 커서 입력 없음
python tools/macos_computer_smoke.py

# 실제 커서를 가로 12px 이동한 뒤 원위치
python tools/macos_computer_smoke.py --move
```

첫 명령은 화면 기록 권한, 두 번째 명령은 화면 기록과 손쉬운 사용 권한이 필요합니다. `--move`는 `AGENT_DRY_RUN`과 달리 실제 입력을 생성하는 가역적 하드웨어 경계 스모크입니다. OpenAI 모델·음성·반복 observe–act 흐름은 검사하지 않으므로 전체 에이전트 인수 통과로 간주하지 않습니다.

### 명령과 실행 중 제어

- 음성: `"Hey Dongwoo"` → 오른쪽 위 `듣는 중` 확인 → 영어 자연어 명령
- 텍스트: 어느 앱에서든 `Control+Option+T`, 같은 자연어 명령 입력
- 음성 비활성 테스트: `python -u head_mouse.py --no-voice`, `Control+Option+T` 사용

두 경로는 같은 에이전트에 최종 문장을 한 번 제출합니다. 작업 중 새 일반 명령은 대기열에 넣지 않습니다.

- 실행 중 중지: `"Hey Dongwoo"` → `듣는 중` → `stop`, `cancel` 또는 `Control+Option+T`
- 추가 질문: 질문 카드가 보이면 `"Hey Dongwoo"` 또는 `Control+Option+T`로 짧게 답변

기본 local backend는 사용자가 요청한 no-confirm 정책입니다. 검증된 한 동작을 별도 승인 발화 없이 실행합니다. `확인`, `진행`, `네`를 요구하거나 `실행 확인` 상태로 전환하지 않습니다. 화면 변경·낮은 신뢰도·권한 부족·취소·입력 검증 실패는 그대로 차단됩니다.

다음 확인 규칙은 `AGENT_BACKEND=openai`에만 적용됩니다.

- 확인 승인: 확인 카드가 보일 때 `확인`, `진행`, `네`
- 확인 거절: `아니오`, `취소`
- 자동 취소: 확인 시간 만료, 얼굴 추적 중단, 수동·전역 일시정지, 프로그램 종료

호출어 감지와 명령 받아쓰기는 마이크 소유권이 겹치지 않는 별도 세션입니다.
`"Hey Dongwoo, open the folder"`를 한 호흡으로 말하지 말고 `듣는 중`이 표시된 뒤
명령을 말합니다. 튜토리얼, 수동 정지, 보정·복구, 텍스트 입력창에서는
호출어가 잠시 꺼집니다. 시작 보정은 자동이며 `R`은 수동 정지나 복구 대기
상태에서만 사용합니다.

OpenAI backend의 확인은 표시된 작업 하나와 바로 다음 위험 동작 하나에만 적용됩니다. 전송·업로드·삭제·이동·구매·설치·시스템 변경·민감정보 입력·저장되지 않은 창 닫기 등은 실행 직전에 확인을 요구합니다. 취소·오류 뒤에는 눌린 마우스 버튼과 modifier를 해제한 뒤 헤드 커서를 복구합니다.

### 화면 범위, 개인정보, 개발 모드

컴퓨터 에이전트는 macOS **주 디스플레이 하나**만 캡처하고 제어합니다. 보조 디스플레이는 지원 범위가 아닙니다. 대상 창을 주 화면으로 옮긴 뒤 사용합니다. 전체 주 화면은 종횡비를 유지한 채 기본 최대 `1600×1000`으로 축소됩니다. 매 프레임의 실제 이미지 픽셀과 디스플레이 논리 좌표를 함께 기록해 변환하며 Retina를 고정 2배로 가정하지 않습니다.

기본 `local` 모드의 transcript와 화면은 `127.0.0.1` Ollama 프로세스 안에서만 처리됩니다. 외부 호스트, 프록시, redirect는 거부합니다.

`AGENT_BACKEND=openai`에서는 다음 데이터가 OpenAI로 전송됩니다.

- 사용자가 확정한 전체 음성·텍스트 transcript
- 최초 실제 주 화면 스크린샷
- 각 액션 묶음 뒤의 실제 주 화면 스크린샷

스크린샷은 현재 Python 프로세스가 소유한 OpenCV 카메라 미리보기, 커서 범위 원, 오른쪽 위 상태 카드를 CoreGraphics 합성 목록에서 제외합니다. 실제 클릭을 가로막는 카메라 미리보기 좌표는 고정 개인정보 마스크로 덮고, 클릭 통과 방식의 두 오버레이는 마스크 없이 제외합니다. 웹캠 얼굴 영상과 미리보기 뒤의 오작동 가능한 UI는 API 스크린샷으로 전송하지 않으며 미리보기와 상태 카드는 로컬 화면에서 계속 보입니다. 다른 앱의 알림·문서·계정 정보는 포함될 수 있으므로 민감한 창과 알림은 실행 전에 닫습니다. 이 전송은 로컬 Ollama 분석이 아닙니다.

`logs/computer_agent.jsonl`에는 transcript 길이, 액션 종류, 검증 좌표·비문자 제어 키, 스크린샷 SHA-256·크기, 전면 앱 bundle ID·숫자 창 ID, 상태·오류만 기록합니다. transcript·액션에서 계산한 digest는 짧은 OTP를 역추적할 수 있어 저장하지 않습니다. 문자·숫자 키는 `<text-key>`로 가립니다. 창 제목과 모델의 최종 문장도 저장하지 않습니다. API 키, 원문 스크린샷, PNG base64, 비밀번호, 일회용 코드, 클립보드 내용은 기록하지 않습니다. 파일은 2MB에서 회전하고 백업 2개까지만 유지합니다. `DEBUG`도 같은 제한을 유지합니다.

`AGENT_DRY_RUN=1`은 모델 액션의 형식·좌표·취소 경로를 개발자가 점검하는 모드입니다. 실제 입력을 생성하지 않으므로 기능 인수 검수나 성공 증거가 아닙니다. OpenAI backend에서는 이 모드도 transcript와 스크린샷을 OpenAI에 전송하고, local backend에서는 loopback Ollama 안에 유지합니다.

실제 인수 절차: [컴퓨터 에이전트 수동 테스트](docs/computer_agent_manual_test.md)

### 현재 제한

- OpenAI 모드만 실제 `OPENAI_API_KEY`와 API 사용 가능 계정이 필요합니다. `--doctor`는 키 존재만 확인하며 유효성·한도는 첫 요청에서 확인됩니다.
- 주 디스플레이 하나만 지원합니다. 보조 화면의 창과 좌표는 제어하지 않습니다.
- 로컬 VLM은 화면이 복잡하거나 작은 글자가 많은 경우 판단이 틀릴 수 있습니다. 8B는 4B보다 대체로 정확하지만 모든 GUI에서 우위인 것은 아닙니다. 실행 전 화면 바인딩과 실행 후 검증이 오동작을 줄이지만 모든 자연어 명령의 성공을 보장하지는 않습니다.
- Qwen3-VL의 클릭·드래그 좌표는 고정 `1000×1000` 상대 좌표로 검증한 뒤 실제 화면 또는 커서 crop 픽셀로 변환합니다.
- API 캡처는 Python 프로세스 소유 창을 제외합니다. 클릭을 가로막는 OpenCV 카메라 미리보기 좌표는 개인정보 마스크로 표시해 그 뒤의 대상을 모델이 클릭하지 않게 합니다. 커서 범위 원과 오른쪽 위 상태 카드는 클릭 통과 창이므로 마스크 없이 제외됩니다.
- 로컬 요청 취소는 Ollama 소켓을 닫고, OpenAI 요청은 응답 대기 중에도 입력 실행을 차단합니다. 두 backend 모두 취소 뒤 새 입력을 실행하지 않습니다.
- 커서 주변 우선 crop, 별도 완료 판정기, 추가 질문 경로 이어받기, 검증된 경로 장기 학습은 기본 local backend 기능입니다. OpenAI backend는 Responses computer tool의 전체 화면 루프와 위험 동작 확인 정책을 사용합니다.
- backend 오류를 기존 경로의 성공으로 표시하거나 자동 재실행하지 않습니다.

## 필요한 macOS 권한

처음 실행할 때 다음 권한이 필요할 수 있습니다.

1. 카메라: Terminal 또는 사용하는 IDE
2. 손쉬운 사용: 접근성 요소 확인, 커서 이동, 클릭, 합성키
3. 입력 모니터링: `Control+Option+Space` 전역 일시정지와 `Control+Option+Esc` 전역 종료
4. 마이크와 음성 인식: 호출어·명령을 처리하는 `Head Mouse Voice`
5. 화면 및 시스템 오디오 녹화: 화면 비전 탐색과 컴퓨터 에이전트 주 화면 캡처

권한 위치는 `시스템 설정 → 개인정보 보호 및 보안`입니다. 일반 실행은 거부된 권한의 macOS 요청을 한 번씩 표시하고 카메라를 열기 전에 종료합니다. 권한을 켠 뒤 Terminal과 Python을 완전히 종료하고 다시 실행합니다.

`손쉬운 사용`에는 실행 Terminal/IDE와 `python head_mouse.py --doctor`가 표시하는 Python 앱을 허용합니다. 현재 Python 3.14 대상은 `/Library/Frameworks/Python.framework/Versions/3.14/Resources/Python.app`입니다. 기존 `Python` 항목이 켜져 있어도 진단이 거부라면 다른 버전의 항목이므로 해당 3.14 앱을 다시 추가합니다. `입력 모니터링`에는 Terminal/IDE와 Python을 허용합니다. 마이크·음성 인식은 `Head Mouse Voice`를 허용합니다.

일반 실행에서는 내부 상태·제스처·모델 로그를 표시하지 않습니다. 권한이 없으면 필요한 권한만 짧게 표시합니다. 상세 점검은 `python head_mouse.py --doctor`를 사용합니다.

권한과 선택한 에이전트 준비 상태만 확인:

```bash
python head_mouse.py --doctor
```

Head Mouse를 실행할 때 사용하는 동일한 Terminal 또는 IDE에서 실행합니다.

카메라를 열지 않고 화면 제어 준비 상태를 표시합니다.

- 실제 Python 실행 경로
- 화면 기록, 손쉬운 사용, 입력 모니터링, 입력 합성 preflight
- `HeadMouseVoice` 실행 파일
- 기본 하이브리드 모드의 화면 기록·Ollama `vision` capability
- `--ax-intent-only`의 화면 캡처 없는 AX 전용 상태
- API 모드의 OpenAI 키 설정 여부·SDK·주 디스플레이 범위

카메라·마이크·음성 인식 TCC는 이 진단에 포함되지 않습니다. 카메라는 일반 실행 호스트, 마이크·음성 인식은 일반 실행 시 나타나는 `Head Mouse Voice` 요청에서 허용합니다.

`[조치 필요]`가 있으면 설정 후 실행 앱을 완전히 재시작합니다. `--doctor`는 권한을 요청하거나 설정을 변경하지 않습니다. 모든 항목이 준비되면 종료 코드 `0`, 조치가 필요하면 `1`입니다. 일반 실행은 실제 입력이 불가능한 권한 상태에서 종료 코드 `2`로 중단합니다.

## 보정과 제어 상태

시작 시 정면을 보고 자연스러운 표정으로 24개의 유효한 얼굴 프레임을 수집합니다. 커서 중심은 24개 `control_point`의 중앙값으로, 눈·입·눈썹 기준도 같은 보정 세션의 중앙값으로 계산합니다.

- `보정 중`: 정면 샘플 수집 · 마우스 동작 차단
- `보정 재시도`: 움직임이 큰 샘플 폐기
- `마우스 제어`: 추적·보정 완료
- `제어 대기`: 얼굴 복귀 후 중앙·중립 표정 확인
- `추적 대기`: 분석 결과 지연 · 오래된 얼굴 표시 제거
- `얼굴 없음`: 장기 얼굴 손실 · 자동 제어 정지
- `제어 정지`: `P` 또는 전역 단축키로 수동 정지

`C`는 현재 한 프레임을 즉시 중심으로 저장하지 않습니다. 현재 프레임에 얼굴이 있을 때만 새로운 24프레임 보정을 시작하며, 얼굴이 없으면 기존 중심을 유지하고 `보정 불가 · 얼굴 없음`을 표시합니다. 보정 도중 얼굴을 잃으면 진행 중인 샘플은 초기화됩니다.

얼굴을 잃는 순간 입·눈썹 hold, 빠른 깜빡임, 스크롤 대기 상태를 초기화하고 진행 중인 드래그를 즉시 놓습니다. 호출어 감시와 진행 중인 받아쓰기도 중단합니다. 얼굴이 돌아와도 첫 프레임에서는 어떤 동작도 실행하지 않습니다. 중립 표정과 보정 중심 안의 고개 위치를 연속 확인하면 마우스 제어와 호출어 대기가 자동으로 복귀합니다. `R`은 복구 확인을 다시 시작합니다.

수동 정지는 얼굴이 보여도 자동 해제되지 않습니다. `R` 또는 `Control+Option+Space`로 재개한 뒤 정면·중립 표정을 잠시 유지하면 제어가 복귀합니다.

## 조작법

- 시작: 24프레임 자동 보정 → 마우스 제어
- `R`: 수동 정지·복구 대기 상태에서 보정/복구 재개
- `H` / `Enter`: 안내 열기·닫기
- `C`: 24프레임 정면 보정
- `P`: 즉시 정지
- `Control+Option+T`: 전역 한글 텍스트 명령창
- `T`: 미리보기 창이 선택된 상태에서 텍스트 명령창
- `Control+Option+Space`: 전역 정지/복구
- 빠른 깜빡임 3회: 클릭
- 초고속 깜빡임 2회: 두 번째 재개방 즉시 더블클릭
- 입 `O` 0.7초: 스크롤 전환
- 스크롤 중 고개 상하: 상하 스크롤
- 양쪽 눈썹 0.5초: 드래그/놓기
- `"Hey Dongwoo"`: 음성 명령 준비
- `Q` / `Esc`: 종료

제스처 오작동 방지:

- 입 O 판정: 머리 중심 + 0.15초 안정
- 큰 움직임·중심 이탈·0.25초 프레임 공백: 진행률 초기화
- 스크롤 진입 후 고개 상하: 스크롤 입력 유지

더블클릭 판정:

- 초고속 2회: 각 깜빡임 0.32초 이하, 눈 뜬 간격 0.20초 이하
- 두 번째 재개방: 첫 클릭 즉시 실행, 약 70ms 뒤 두 번째 클릭
- 더 느린 3회: 일반 클릭
- 얼굴 손실·일시정지·커서 이탈: 두 번째 클릭 취소

오른쪽 위 상태 오버레이:

- 기본 활성 · 주 디스플레이 오른쪽 위 · 다른 앱과 Space 위에도 표시
- 앱 포커스를 가져오지 않는 클릭 통과 카드
- `보정 중 0/24`, `보정 재시도`, `제어 정지`, `얼굴 없음`, `추적 대기`, `제어 대기`
- `마우스 제어`, `클릭`, `더블클릭`, `드래그`, `스크롤`
- `"Hey Dongwoo" 대기`, `듣는 중`, `처리 중`, `추가 정보 필요`, `실행 확인`(OpenAI 또는 disabled fallback 전용)
- `--no-status-overlay`: 상태 카드 숨김

미리보기 표시:

- 상단 상태: `보정 중`, `마우스 제어`, `스크롤`, `드래그`, `듣는 중`, `처리 중`, `얼굴 없음`, `제어 정지`
- 하단 자막: 클릭·모드 전환·오류 결과
- 우측 진행 막대: 입 O·눈썹 진행률 · 빠른 깜빡임 횟수
- `--tutorial`: 시작 안내 표시
- `H`: 안내 열기·닫기

`--no-screen-overlay`는 커서 주변 분석 원만 숨기며, 오른쪽 위 상태 카드는
유지됩니다.

## 즉시 일시정지와 비상 종료

커서를 잠시 멈추고 프로그램은 계속 실행하려면 다음 단축키를 사용하세요. 일시정지 요청 순간부터 커서 이동, 클릭, 스크롤, 음성 입력과 문자 전송을 차단하고 진행 중인 드래그를 놓습니다.

- `P`: 미리보기 창에서 일시정지. 길게 눌러도 다시 켜지지 않음
- `R`: 미리보기 창에서 얼굴·고개 중립 확인 후 복구
- `Control+Option+Space`: 포커스와 무관한 전역 일시정지/복구

프로그램을 완전히 종료하는 수단은 다음과 같습니다.

- `Control+Option+Esc`: 미리보기 포커스와 무관한 macOS 전역 비상 정지
- Terminal에서 `Ctrl+C`
- 미리보기 창의 `Q` 또는 `Esc`

머리로 이동한 포인터가 화면 모서리에 닿으면 정확한 PyAutoGUI 비상점보다
1px 안쪽에서 자연스럽게 고정됩니다. 제어 상태와 가속은 유지되며 고개를
중앙이나 반대 방향으로 움직이면 즉시 빠져나옵니다. 물리 마우스로 비상
모서리에 직접 진입하는 동작과 전역 정지키는 입력 해제용 안전장치로
유지됩니다.

모든 종료 경로는 눌린 왼쪽 버튼, 명령·호출어 음성 도우미, 화면 분석 원,
오른쪽 위 상태 카드, 카메라, Vision worker, 전역 이벤트 탭과 OpenCV 창을
정리합니다.

## 커서 감도와 즉시 정지

이 프로그램은 고개가 보정 중심에서 벗어난 동안 해당 방향으로 계속 이동하는 상대 제어 방식입니다. 따라서 고개를 돌린 위치에서 그대로 멈추면 커서도 계속 움직이며, 보정 중심의 deadzone 안으로 돌아오거나 일시정지 단축키를 눌러야 멈춥니다.

기본값은 작은 얼굴 추적 흔들림에 반응하지 않도록 가로 시작/정지 deadzone을 `0.020/0.018`, 세로를 `0.010/0.008`로 분리했습니다. 고개가 정지 구간에 들어오면 그 프레임에서 바로 멈춥니다. 같은 방향을 유지하면 `1.20초` 기준의 일정한 가속도가 계속 더해지고, 중앙 복귀·방향 반전·얼굴 손실에서 가속 상태가 즉시 초기화됩니다.

적응형 응답은 중립 근처의 작은 움직임에는 deadzone 안정화를 유지하지만, 크고 의도적인 움직임에는 지연·가속 시간을 자동으로 줄이고 즉시 속도를 올립니다. 기본 반응값은 `0.90`, 정밀 이동 대기/가속 램프는 `0.20/0.60초`, 작은 움직임의 최저 속도 비율은 `0.006`입니다. 얕은 고개 움직임의 지속 가속도도 낮춰 세밀한 위치 조정이 쉽고, 큰 움직임의 최고 속도는 유지됩니다. 최저 속도는 `--precision-speed-fraction`으로 조정할 수 있습니다. 반응 계수는 실제 경과 시간 기준으로 정규화되어 카메라 FPS가 달라도 가속 느낌이 크게 달라지지 않습니다. 이전 고정 응답과 비교하려면 `--no-adaptive-response`로 끌 수 있습니다.

로컬 사용자 적응은 별도 기능입니다. 안정된 중립 구간의 흔들림, 성공 동작 전 고개 이동 범위, 성공한 화면 대상까지의 거리, 명시적으로 선택해 성공한 검색 엔진만 고정 구간 통계로 누적합니다. 충분한 표본 묶음마다 허용되는 조정 폭이 한 단계씩 누적되므로, 다음 실행의 deadzone·상하 게인·최고 속도·커서 탐색 반지름이 제한 범위 안에서 점진적으로 바뀝니다. 한 번에 반영하는 폭은 최대 4단계로 제한하고, 오래된 구간 통계는 정해진 크기에서 절반 감쇠해 최근 습관이 다시 반영될 수 있게 합니다. 실행 중 값을 바꾸어 복구·스크롤 기준과 어긋나게 하지 않습니다. 검색 엔진은 명시적 성공이 5회 이상이고 전체의 70% 이상일 때만 기본값으로 사용하며, 명령에서 엔진을 직접 말하면 학습값보다 항상 우선합니다.

이 기능은 시선 추적이 아닙니다. 현재 카메라 분석에는 홍채·동공 벡터가 없으므로 초점 습관은 성공한 커서/AX 대상 거리로만 추정합니다. 음성 원문, 검색어, 파일명, 창 제목, 화면 이미지, 얼굴 특징 원본, 정확한 커서·고개 좌표는 적응 프로필에 저장하지 않습니다.

개인화는 두 층입니다. 기존 적응 프로필은 검색엔진 선호와 머리·커서 튜닝을 제공하고, 에이전트 장기 기억은 실제 결과가 검증된 `의도 + 최대 6개 도구 순서 + 앱 종류 + 넓은 시간대`를 최대 64개 경로로 집계합니다. 같은 문맥에서 증거가 3회 이상이고 성공률이 2/3 이상인 경로만 최대 3개, 2KB 이하의 planner 힌트로 사용합니다. 현재 명령은 기억보다 항상 우선하며 카운터는 정해진 크기에서 절반 감쇠합니다.

이 기억은 모델 가중치를 재학습하지 않습니다. 검색어·파일명·경로·URL·창 제목·명령 원문·좌표·스크린샷·정확한 시각을 저장하지 않고 `web_search`, `appkit_activate`, `computer_use` 같은 고정 enum과 성공/실패만 저장합니다. 따라서 사용 습관에 맞춰 검증된 실행 경로의 순위를 개선하지만, 사용자가 말하지 않은 개인 파일 내용을 추측하거나 기억하지는 않습니다.

기본 최고 속도 배율은 `1.56`입니다. 이전 `1.30` 대비 정확히 `20%` 높고, deadzone과 `--braking 1.0`은 그대로라 중앙 복귀 시에는 같은 프레임에서 정지합니다.

고개를 조금 돌렸을 때 움직이지 않게 하면서 아래쪽 이동 편의는 유지하려면 다음 안정형 프로필을 권장합니다.

```bash
python head_mouse.py \
  --sensitivity 1.44 \
  --horizontal-deadzone 0.022 \
  --horizontal-stop-deadzone 0.020 \
  --vertical-deadzone 0.010 \
  --vertical-stop-deadzone 0.008 \
  --down-gain 1.6 \
  --braking 1.0
```

`--sensitivity`는 최고 이동 속도만 조절합니다. 값을 낮춰도 움직임이 시작되는 고개 각도는 바뀌지 않습니다. 작은 고개 움직임을 무시하려면 가로/세로 `--*-deadzone`을 `0.002`씩 높이고, 해당 `--*-stop-deadzone`은 시작값보다 `0.002` 정도 작게 유지하세요. 아래로 고개 내리기가 힘들다면 deadzone 전체를 낮추기보다 `--down-gain`을 `1.7`처럼 조금씩 높이세요. 위 방향과 가로 민감도는 그대로 두고 아래 방향만 쉽게 만들 수 있습니다.

Vision의 Y 좌표는 화면 좌표로 변환되므로 양수 Y 변화가 화면 아래 방향입니다. 기본값은 아래 방향에만 `1.6`배 게인을 적용합니다.

| 옵션 | 기본값 | 의미 |
|---|---:|---|
| `--doctor` | 꺼짐 | 권한·음성 도우미·선택한 API 또는 Ollama 준비 상태만 확인하고 종료 |
| `--sensitivity` | `1.56` | 커서 최고 속도 배율. 이전 기본값보다 20% 빠름 |
| `--smoothing` | `0.90` | 가속·방향 전환 시 목표 속도에 도달하는 반응성 |
| `--braking` | `1.0` | 입력이 줄었을 때 감속하는 반응성. `1.0`이면 즉시 반영 |
| `--hold-acceleration-time` | `1.20` | 같은 방향 유지 시 최고 속도까지 가속하는 기준 시간 |
| `--control-point-y-weight` | `0.40` | 코의 세로 움직임을 control point에 반영하는 비율 |
| `--vertical-gain` | `1.0` | 위·아래 전체 입력 게인 |
| `--down-gain` | `1.6` | 화면 아래 방향에만 추가되는 게인 |
| `--horizontal-deadzone` | `0.020` | 정지 상태에서 X 이동을 시작하는 임계값 |
| `--horizontal-stop-deadzone` | `0.018` | 이동 중 X축을 다시 정지하는 임계값 |
| `--vertical-deadzone` | `0.010` | 정지 상태에서 Y 이동을 시작하는 임계값 |
| `--vertical-stop-deadzone` | `0.008` | 이동 중 Y축을 다시 정지하는 임계값 |
| `--scroll-deadzone` | `0.012` | control point 기반 스크롤 임계값 |
| `--scroll-speed` | `1.30` | 스크롤 속도 배율. 이전 속도보다 30% 빠름 |
| `--face-loss-pause` | `2.0` | 얼굴 장기 손실 후 자동 제어 정지까지의 초 |
| `--camera-timeout-retries` | `5` | 치명적 오류 전 허용하는 연속 1초 타임아웃 수 |
| `--preview-fps` | `15` | 커서 추적과 분리된 미리보기 변환 최대 FPS (`1`~`60`) |
| `--no-adaptive-response` | 꺼짐 | 큰 의도적 움직임을 빠르게 반영하는 적응형 응답을 끔 |
| `--no-user-adaptation` | 꺼짐 | 로컬 사용자 습관 집계와 자동 튜닝을 끔 |
| `--adaptation-profile` | `~/Library/Application Support/HeadMouse/adaptive-profile-v1.json` | 원문 없는 로컬 적응 프로필 경로 (`0600`) |
| `--tutorial` | 꺼짐 | 시작 안내를 표시하고 제어를 대기. `R`로 안내를 닫고 보정 시작 |
| `--listen-on-start` | 꺼짐 | 첫 얼굴 보정 뒤 명령 듣기를 한 번 자동 시작. 로그인 호출어 실행기가 사용 |
| `--language` | `en-US` | 음성 인식 언어 코드 |
| `--wake-word` | `Hey Dongwoo` | 음성 명령 호출어 |
| `--no-status-overlay` | 꺼짐 | 오른쪽 위 현재 기능 표시 숨김 |
| `--screen-assistant` | 켜짐 | 커서 AX → 실제 전면 창 AX → 커서 원형 VLM → 실제 전면 창 VLM |
| `--ax-intent-only` | 꺼짐 | 화면 기록·Ollama 없는 AX 전용 명령 모드 |
| `--no-screen-assistant` | 꺼짐 | 음성·텍스트 화면 명령을 끄고 머리 마우스만 사용 |
| `--screen-model` | `qwen3-vl:4b` | `vision` 기능이 있는 Ollama 모델 |
| `--screen-llm-url` | `http://127.0.0.1:11434` | 스크린샷 전송이 허용되는 loopback Ollama 주소 |
| `--screen-radius` | `160` | 커서 원형 시각 탐색 반지름. 미지정 시 `--intent-radius`와 동일 |
| `--screen-policy` | `relaxed` | `relaxed`: 한 대상 실행 허용 · `strict`: 기존 저위험 allowlist |
| `--no-screen-overlay` | 꺼짐 | 커서 주변 반투명 분석 원 숨김 |
| `--screen-confidence` | `0.82` | 자동 클릭에 필요한 최소 모델 confidence |
| `--screen-timeout` | `60` | 로컬 비전 LLM 응답 제한 시간(초) |
| `--screen-result-max-age` | `30` | 클릭을 허용할 캡처 결과 최대 나이(초) |
| `--screen-cursor-drift` | `80` | 분석 중 허용할 커서 이동 거리(px) |
| `--intent-radius` | `160` | 1차 커서 AX 탐색과 반투명 표시 원의 반지름 |
| `--intent-grid-spacing` | `45` | AX 좌표 격자 간격 |
| `--intent-auto-score` | `0.60` | 자동 확정 최소 규칙 점수 |
| `--intent-auto-margin` | `0.15` | 1·2위 자동 확정 최소 점수 차 |
| `--intent-prompt-timeout` | `5` | 화면 후보 번호 선택·확인 제한 시간 |
| `--interaction-log` | `<프로젝트>/logs/interactions.jsonl` | 이미지·음성 원본 없는 진단 JSONL (`0600`) |
| `--no-interaction-log` | 꺼짐 | 화면 명령 진단 로그 끔 |
| `--no-voice` | 꺼짐 | 호출어와 음성 기능만 끔. `Control+Option+T` 텍스트 명령과 화면 에이전트는 유지 |

가로와 세로의 `--*-stop-deadzone`은 각각 해당 `--*-deadzone`보다 작아야 합니다. 전체 옵션은 다음 명령으로 확인할 수 있습니다.

```bash
python head_mouse.py --help
```

## 프레임 처리와 타임아웃

캡처 해상도는 640×480입니다. AVFoundation→Vision 입력은 최대 3프레임, Vision→제어 결과는 최대 8프레임 FIFO로 유지합니다. 30FPS 한 프레임짜리 눈 감김을 보존하면서 오래된 프레임이 무한히 쌓이는 일은 막습니다. Vision worker는 `CVPixelBuffer`를 JPEG 변환 없이 직접 분석합니다.

Vision의 얼굴 결과는 BGR 미리보기 복사보다 먼저 제어 루프에 전달됩니다. 미리보기 변환은 별도의 최신 프레임 전용 worker에서 기본 15FPS로 처리되므로, 복사가 느려도 다음 Vision 분석과 커서 반응을 막지 않습니다. 영상과 얼굴 표시점은 같은 캡처 시각의 packet으로 묶으며, 미리보기 복사 오류나 설정 FPS 기준으로 오래된 영상(기본 0.5초)에는 얼굴 표시점을 지우고 `미리보기 오류/지연` 경고를 냅니다. 로컬 `P/Q` 키도 최대 8ms 단위로 제스처와 커서 출력보다 먼저 확인하고, 미리보기 자체는 Vision 결과가 잠시 없더라도 독립적인 30Hz 주기로 자막 만료와 상태를 갱신합니다.

한 번의 일시적인 프레임 타임아웃으로 종료하지 않습니다. 정상 프레임을 받으면 연속 실패 횟수를 초기화하고, 기본적으로 5회의 연속 1초 타임아웃에서만 오류 종료합니다.

## 참고한 접근성 프로그램의 UX 원칙

이번 반응·피드백 개선에는 다음 공식 구현과 문서의 공통 원칙을 반영했습니다.

- [Apple Head Pointer](https://support.apple.com/guide/mac-help/use-head-pointer-mchlb2d4782b/mac): 포인터 속도와 이동 시작 범위를 분리하고, 즉시 일시정지·재보정 상태를 화면에 표시합니다.
- [Google Project Gameface](https://developers.googleblog.com/project-gameface-launches-on-android/): 사용자가 카메라 피드와 제스처 임계값을 보며 표정 크기·속도를 조절하도록 합니다.
- [Enable Viacam](https://github.com/cmauri/eviacam): X/Y 감도, 떨림 완화, 정지 임계값을 분리하고 클릭 종류와 얼굴 손실 상태를 시각화합니다.
- [OpenTrack Alpha Spectrum filter](https://github.com/opentrack/opentrack/blob/master/filter-alpha-spectrum/README.md): 작은 움직임은 더 안정화하고 큰 움직임은 더 빠르게 추종하는 이동량 기반 필터를 사용합니다.

## 음성 입력 도우미

음성 도우미를 사용하려면 Xcode Command Line Tools가 설치된 상태에서 로컬로 빌드하세요.

```bash
./build_voice_helper.sh
```

### `HeadMouseVoice`을(를) 열지 않음 경고

Chrome 등으로 내려받은 프로젝트에는 macOS의 다운로드 격리(`quarantine`) 표시가 붙습니다. 이 저장소의 음성 도우미는 로컬에서 ad-hoc 서명되므로 코드가 빌드 후 변조되지 않았는지는 확인할 수 있지만, Apple Developer ID로 서명되고 Apple에 공증된 배포 앱은 아닙니다. 따라서 처음 실행할 때 “Apple은 악성 코드가 없음을 확인할 수 없습니다”라는 Gatekeeper 경고가 나타날 수 있습니다.

프로젝트를 받은 출처와 소스 내용을 신뢰하는 경우에만 다음 순서로 이 앱 하나를 허용하세요.

1. 경고 창에서 `완료`를 누릅니다. `휴지통으로 이동`은 누르지 마세요.
2. 곧바로 `시스템 설정 → 개인정보 보호 및 보안`을 열고 아래쪽 `보안` 영역으로 이동합니다.
3. `HeadMouseVoice`가 차단되었다는 안내 옆의 `그래도 열기`를 누릅니다. 이 버튼은 앱 실행을 시도한 뒤 약 한 시간 동안만 표시될 수 있습니다.
4. 로그인 암호나 Touch ID로 승인한 뒤 다시 나타나는 경고에서 `열기`를 누릅니다.
5. Terminal로 돌아와 `python head_mouse.py`를 다시 실행하고, 이어서 나타나는 `Head Mouse Voice`의 마이크와 음성 인식 권한을 각각 허용합니다.

버튼이 보이지 않으면 `python head_mouse.py`로 한 번 더 실행을 시도한 직후 설정 화면을 다시 확인하세요. 회사나 학교에서 관리하는 Mac은 관리 정책 때문에 예외 허용 버튼이 없을 수 있습니다.

프로젝트는 Gatekeeper 전체를 끄는 명령이나 전체 폴더의 격리 표시를 지우는 명령을 요구하지 않습니다. 빌드 스크립트도 사용자의 보안 결정을 우회하지 않도록 격리 표시를 자동 삭제하지 않습니다. 다른 사용자에게 경고 없이 배포하려면 개발자가 Apple Developer ID로 앱을 서명하고 공증한 뒤 공증 티켓을 앱에 첨부해야 합니다.

경고의 의미와 예외 허용 절차는 [Apple의 공식 안내](https://support.apple.com/ko-kr/102445)에서도 확인할 수 있습니다.

기본 호출어는 `"Hey Dongwoo"`, 음성 인식 언어는 영어(`en-US`)입니다. 프로그램이
활성화되면 오른쪽 위에 `"Hey Dongwoo" 대기`가 표시됩니다. 호출어를 말하고
`듣는 중`으로 바뀐 뒤 명령을 말합니다. 호출어는 최대 32자의 표시 가능한
문구로 바꿀 수 있습니다.

```bash
python head_mouse.py --language en-US
python head_mouse.py --wake-word "헤드 마우스"
```

음성 인식이 불안정하거나 명령 해석을 확인하려면 어느 앱에서든 `Control+Option+T`를 누릅니다. 미리보기 창이 선택된 상태에서는 `T`도 사용할 수 있습니다. 한글 텍스트 명령창에 입력한 문장은 음성과 같은 라우터·에이전트·실행기를 사용하며 Terminal에는 `[텍스트 명령]`으로 표시됩니다. 검색·앱 실행·바탕화면 항목 열기는 현재 창과 무관하게 바로 실행됩니다. 클릭·스크롤·단축키는 입력창을 열기 전에 고정한 작업 앱·창·커서와 새 얼굴 프레임을 다시 확인합니다. `--no-voice`에서도 이 경로는 유지됩니다.

호출어 대기 중에는 `Head Mouse Voice`가 마이크를 사용하므로 macOS의
주황색 마이크 표시가 계속 보일 수 있습니다. Apple 음성 인식은 시스템
설정과 환경에 따라 네트워크를 사용할 수 있습니다. 호출어가 아닌 주변
음성은 컴퓨터 명령으로 전달하지 않습니다. 항상 듣기를 끄려면
`--no-voice`를 사용하고 `Control+Option+T`로 명령합니다.

일반 명령은 먼저 에이전트가 전체 의미와 현재 화면을 함께 판단합니다. 에이전트가 `검색`, `앱 실행`, `URL 열기`로 계획하면 셸 문장을 생성하지 않고 아래 검증된 로컬 도구를 호출합니다. 헤드 마우스 자체 종료와 명시적 받아쓰기만 일반 에이전트를 우회합니다.

- `알트탭해줘` / `앱 전환해줘`: `Command+Tab`
- `이전 앱으로 전환해줘`: `Command+Shift+Tab`
- `현재 프로그램 종료해줘` / `현재 앱 종료해줘`: 음성 시작 때 전면인 앱을 즉시 종료. 헤드 마우스 미리보기가 전면이면 헤드 마우스 정상 종료
- `프로그램 종료해줘` / `프로그램 꺼줘`: 헤드 마우스 자체를 즉시 정상 종료
- `무제 폴더 꺼줘` / `무제 폴더를 꺼 주라고`: 같은 제목의 창이 하나일 때 `AXCloseButton` 실행
- `현재 창 닫아줘`: 전면 창의 `AXCloseButton` 실행
- `현재 창 최소화해줘`: 전면 창의 `AXMinimizeButton` 실행
- `ChatGPT 어플 바탕화면으로 줄여줘`: 실행 중인 앱 이름 확인 후 해당 창 최소화
- `헤드 마우스 종료해줘`: 헤드 마우스 자체를 즉시 정상 종료
- `커맨드 시프트 P 눌러줘`: 일반 합성키
- `터미널 열어줘` / `크롬으로 전환해줘`: 앱 실행 또는 전면 전환
- `아래로 두 번 스크롤해줘`: 현재 앱에 제한된 실제 스크롤 입력
- `복사해줘` / `붙여넣어줘` / `새 탭 열어줘` / `새로고침해줘`: 검증된 키 조합
- `현재 Google 탭 하나만 꺼줘`: 현재 앱에 `Command+W` 1회
- `재생해줘` / `일시 정지해줘`: 현재 앱에 Space 입력
- `구글에서 선글라스 검색해줘`: 기본 브라우저에 인코딩된 Google 검색 열기
- `Google에 선글라스 검색해줘`: `Google에`를 제외한 `선글라스`만 검색
- `네이버에 안녕` / `네이버에서 안녕 검색해줘`: Naver에서 `안녕`만 검색
- `다음에 안녕` / `덕덕고에 안녕`: Daum/DuckDuckGo에서 `안녕`만 검색
- `빙에서 인공지능 검색해줘` / `소고우에서 중국 뉴스 검색해줘`: 지정한 엔진에서 검색
- `크롬으로 네이버에서 안녕 검색해줘`: Chrome과 Naver를 각각 브라우저·검색 엔진으로 분리
- `크롬 열고 네이버에 안녕 검색해줘`: Chrome에서 Naver 검색 한 번으로 병합
- `보고서.pdf 열고 구글에 내용 검색해줘`: 파일 열기 입력 실행 뒤 `내용` 검색
- `무제 폴더 열고 덕덕고에 안녕 검색해줘`: 실제 Desktop 폴더가 하나로 확인되면 열고 검색
- `크롬에서 macOS 헤드 트래킹 검색해줘`: Chrome에 검색 열기
- `바탕화면에서 무제 폴더 열어줘`: 활성 창과 무관하게 Desktop 항목 열기
- `바탕화면에 무제 폴더 검색해줘`: Finder에서 해당 항목 표시·선택
- `문제 풀도 열어줘`처럼 음성 인식이 흔들려도 실제 Desktop 폴더 중 유일한 이름만 제한적으로 보정
- `브라우저에서 요즘 인기 있는 선글라스를 알아봐줘`: 로컬 LLM이 검색 의도와 검색어를 분리해 기본 브라우저로 실행
- `https://example.com 열어줘`: HTTP(S) 주소 열기

지원 검색엔진은 `Google`, `Bing`, `Yahoo`, `Yandex`, `DuckDuckGo`, `Baidu`, `Naver`, `Daum`, `Ecosia`, `Seznam`, `Startpage`, `360 Search`, `Qwant`, `Sogou`, `Cốc Cốc`입니다. 각 서비스의 한글·영문 별칭을 고정 카탈로그로 정규화하고, 서비스별 검색 매개변수로 URL을 만듭니다. 이 목록은 [StatCounter 세계 점유율](https://gs.statcounter.com/search-engine-market-share/all/worldwide)이 개별 공개하는 상위 6개와 [Similarweb 검색엔진 범주](https://www.similarweb.com/top-websites/computers-electronics-and-technology/search-engines/)의 주요 지역 서비스를 합친 **지원 목록**이며, 7~15위의 정확한 세계 점유율 순위라는 뜻은 아닙니다.

에이전트는 문장 전체에서 목표와 필요한 여러 단계를 세우되 한 번에는 한 동작만 출력합니다. 검색 도구는 `검색 엔진 / 브라우저 / 검색어`를 별도 필드로 검증하므로 서비스 이름이 검색어에 섞이지 않습니다. 엔진을 생략하면 충분히 누적된 로컬 선호를 사용하고, 선호가 아직 없으면 Google을 사용합니다. 직접 URL은 HTTP(S)만, 앱 실행은 AppKit 경계만 허용합니다. 화면 입력은 캡처 크기 안의 좌표, 허용 키, 제한된 드래그 경로로 검증합니다. 임의 셸 명령이나 파일 경로를 모델이 실행할 수 없습니다.

연결 명령도 하나의 목표로 제출합니다. `폴더 열고 그 안의 보고서 파일 열어줘`, `검색하고 첫 결과 열어줘`, `크롬을 열고 네이버에서 안녕 검색해줘`처럼 새 화면을 다시 봐야 하는 요청을 local/OpenAI backend가 단계별로 계속 처리합니다. 각 동작 뒤 실제 변경 화면을 다시 보고, 이전 동작이 실패하면 성공으로 가정하지 않고 다른 경로를 계획하거나 명확히 중단합니다.

기본 local backend와 검증된 종료 빠른 경로는 두 번째 `확인` 없이 실행합니다. OpenAI computer tool이 저장되지 않은 앱·문서를 닫는 경우에는 OpenAI 전용 위험 확인 정책이 적용됩니다. 음성 시작 시 전면 앱을 고정하고 실행 직전에 다시 대조하므로, 그 사이 실제 작업 앱이 바뀌면 다른 앱을 종료하지 않고 취소합니다. 음성 도우미만 잠깐 전면에 온 경우에는 처음 고정한 작업 앱을 복원한 뒤 종료 요청을 보냅니다. 음성 시작 당시 Head Mouse 미리보기가 전면이면 Head Mouse 자체를 정상 종료합니다. macOS 입력 합성 권한이 없으면 성공 로그를 남기지 않고 거부합니다. `Control+Option+Space`, `Control+Option+Esc`는 전역 정지/종료 전용입니다.

얼굴을 잃거나 제어가 정지되면 진행 중인 음성 입력을 취소합니다. 제어 불가 상태에서 완료된 음성 결과는 현재 입력창에 전송하지 않습니다.

스크롤 모드에서 음성을 시작할 때는 명령 받아쓰기 도우미가 실제로 시작된
뒤에만 스크롤 모드를 종료합니다. 권한 확인 등으로 시작이 실패하면 기존
스크롤 상태를 유지합니다. 음성 도우미가 비정상적으로 끝나지 않더라도
Python 쪽 제한 시간이 지나면 입력을 종료하고 안전한 경우 호출어 대기와
마우스 제어를 복구합니다. 복구 카드가 보일 때는 정면을 잠시 바라보세요.

## 제한형 커서 주변 화면 도우미

이 절의 AX·커서 원형 도우미는 `AGENT_BACKEND=disabled`에서 사용하는 제한형 fallback입니다. 기본 local/OpenAI 에이전트가 활성일 때 일반 자연어 명령은 화면 전체 반복 에이전트로 한 번만 제출되며, 오류 뒤 이 fallback을 자동 재실행하지 않습니다.

화면 도우미의 기본 선택식은 `명령 일치 0.55 + 최근 궤적 0.30 + 현재점 0.15`입니다. 호출어 감지 직전 1초 경로를 고정하고, 먼저 커서 주변 `160px`의 최대 49개 격자와 경로 최대 20개 지점에서 macOS 접근성 요소를 찾습니다. 자식 텍스트를 맞힌 경우 실행 가능한 부모를 최대 5단계까지 찾고 같은 AX 객체는 `CFEqual`로 합칩니다.

1차 탐색에 명령과 맞는 후보가 없으면 먼저 커서 아래 창의 AX 트리를 확인하고, 이어서 음성 시작 시 실제 전면 창의 AX 트리를 제한된 시간·노드 수 안에서 훑습니다. AX로도 못 찾으면 커서 원형을 로컬 VLM으로 확인한 뒤 실제 전면 창에 묶인 주 화면 캡처로 범위를 넓힙니다. Head Mouse 미리보기나 알림센터가 일시적으로 전면 프로세스로 잡혀도 가장 위의 실제 일반 창을 사용합니다. 전면 창 밖의 시각 후보는 제거합니다.

1위 점수가 `0.60` 이상이고 2위와 `0.15` 이상 차이 나면 기존 얼굴·창·커서·AX identity 안전 검사를 거쳐 검증된 AX 동작을 실행합니다. Finder가 `AXOpen`을 표시하지만 거부하는 파일·폴더는 같은 Finder/PID/창, 정확한 이름·역할, 거의 같은 화면 위치를 다시 확인한 뒤 네이티브 더블클릭으로 전환합니다. Finder가 포인터 hover나 첫 클릭 뒤 같은 아이콘의 AX wrapper를 교체해도 이 안정 식별값이 같으면 실행을 이어갑니다. 애매하면 상위 3개에 `1·2·3`을 표시하고 후속 음성을 자동으로 한 번 더 받습니다. 자동 듣기가 시작되지 않으면 프롬프트가 유지된 동안 `"Hey Dongwoo"`로 재시도할 수 있습니다. 이때 커서·클릭·스크롤·드래그는 정지하며, 5초 TTL이 끝나면 음성 도우미도 즉시 종료되고 추적이 복귀됩니다. `삭제·전송·공유·종료`는 `relaxed`에서도 첫 발화로 실행하지 않으며 같은 창과 같은 AX 객체가 유지된 상태에서 `확인`을 한 번 더 말해야 합니다. `취소`, 5초 만료, 앱 전환, 얼굴 손실, 일시정지는 대기 동작을 폐기합니다.

제한형 fallback 실행:

```bash
AGENT_BACKEND=disabled python -u head_mouse.py
```

기본 음성 모드는 카메라·마이크·음성 인식·손쉬운 사용·입력 모니터링·화면 녹화 권한이 필요합니다. `--no-voice`의 텍스트 명령은 마이크·음성 인식 권한 없이 작동합니다. `python head_mouse.py --doctor`로 상태를 확인합니다. 화면 캡처를 쓰지 않는 AX 전용 fallback은 `AGENT_BACKEND=disabled python head_mouse.py --ax-intent-only`입니다.

탐색 순서는 `커서 주변 AX → 커서 창 AX → 실제 전면 창 AX → 커서 원형 OpenCV+로컬 VLM → 실제 전면 창 OpenCV+로컬 VLM`입니다. 반투명 청록색 `160px` 원은 우선 탐색 범위입니다. 원 밖의 대상도 실제 전면 창 안에서 이어서 찾습니다.

기본 실행을 위해 음성 도우미를 빌드하고 [Ollama](https://ollama.com/download)와
`qwen3-vl:4b` 또는 `qwen3-vl:8b-instruct`를 준비합니다. M4 Max 36GB의
품질 우선 설정은 `qwen3.6:latest`입니다.

Ollama 앱이 실행 중이지 않다면 별도 Terminal에서 서버를 먼저 시작해 그대로 두세요.

```bash
ollama serve
```

Ollama가 이미 백그라운드에서 실행 중이면 위 명령을 다시 실행하지 않아도 됩니다. 다른 Terminal에서 버전을 확인하고 모델을 받습니다.

```bash
ollama --version
ollama pull qwen3-vl:8b-instruct
# M4 Max 36GB 품질 우선:
ollama pull qwen3.6
```

준비가 끝나면 Head Mouse를 시작합니다.

```bash
python -u head_mouse.py
```

기본 `relaxed` 정책은 일반 단일 화면 동작을 폭넓게 처리하지만 삭제·전송·공유·종료의 2단계 확인은 해제하지 않습니다. 기존 제한 정책은 `--screen-policy strict`, 원 표시는 `--no-screen-overlay`로 선택합니다.

사용 순서는 다음과 같습니다.

1. 커서를 원하는 대상 가까이에 두면 1차 탐색이 가장 빠릅니다. 멀리 있어도 이름을 구체적으로 말하면 실제 전면 창의 AX와 VLM까지 자동 확장됩니다. 방금 지나친 AX 후보는 최근 경로에서도 복구됩니다.
2. `"Hey Dongwoo"`를 말하고 오른쪽 위 `듣는 중`을 확인한 뒤 영어 명령을 말합니다. 또는 어느 앱에서든 `Control+Option+T`를 눌러 같은 명령을 입력합니다.
3. `파일 첨부 버튼 눌러줘`, `화면 명령 설정 버튼 열어줘`처럼 버튼과 동작을 구체적으로 말합니다.
4. `처리 중` 동안 고개와 커서를 그대로 유지합니다.
5. 번호가 보이면 `1번`, `2번`, `3번`, `취소` 중 하나를 말하거나 `Control+Option+T`로 입력합니다. 확인 표시도 `확인` 또는 `취소`를 말하거나 입력합니다.
6. AX 동작이 있으면 좌표 클릭 없이 요소를 직접 실행합니다. AX 동작이 없는 파일·폴더의 `열어줘`는 첫 클릭 뒤 75ms에 창·대상·얼굴을 다시 확인하고 두 번째 클릭합니다. 전체 클릭 간격이 0.45초를 넘으면 취소합니다. 얼굴이 유효하면 즉시 추적을 재개하고, 얼굴을 잃었으면 정면 복귀 후 재개합니다.

이름 없는 `+` 첨부 아이콘은 `relaxed`에서만 처리합니다. VLM이 후보를 고른 뒤 macOS AX에서 이름·식별자가 완전히 비어 있는 활성 `AXButton + AXPress`와 동일 요소 identity가 확인돼야 실행합니다. `Delete attachment`처럼 다른 이름이 있으면 거부합니다.

파일 첨부는 각 화면 단계별로 명령합니다. 커서를 가까이 두면 빠르지만 대상이 원 밖이어도 이름으로 찾습니다.

1. 웹페이지에서 `파일 첨부 버튼 눌러줘`
2. 파일 선택 창에서 `보고서.pdf 파일 선택해줘`
3. 파일이 선택된 것을 확인한 뒤 `열기 버튼 눌러줘` 또는 `선택한 파일 첨부해줘`

`보고서.pdf 선택해줘` 또는 `보고서.pdf 파일 골라 줘`는 파일 행을 한 번 클릭해 **선택만** 합니다. `보고서.pdf 열어줘`는 첫 클릭 뒤 같은 창·같은 접근성 객체인지 다시 확인하고 두 번째 클릭합니다. `이 파일 열어줘`와 `이 폴더 열어줘`는 커서 바로 아래의 검증된 파일·폴더만 사용합니다. `바탕화면에서 무제 폴더 열어줘`처럼 위치와 이름을 함께 말하면 활성 창을 보지 않고 실제 `~/Desktop` 항목 하나를 LaunchServices로 엽니다. `검색해줘`는 파일을 실행하지 않고 Finder에 표시합니다. 위치를 생략한 폴더 명령도 Desktop의 실제 폴더 하나와만 명확히 대응할 때 이 빠른 경로를 사용합니다. `파일을 선택해서 업로드해줘`처럼 여러 화면 단계를 한 문장으로 요청하면 실행하지 않습니다.

음성·텍스트 입력은 기본적으로 같은 로컬 화면 에이전트 명령입니다. 정해진 어미가 없어도 문장 전체를 빠른 로컬 도구 → 커서 주변 → 현재 창 AX → 주 화면 VLM 순서로 해석합니다. 해석하지 못한 문장을 현재 입력창에 자동 입력하지 않습니다.

받아쓰기는 명시적으로 시작합니다.

- `받아쓰기 오늘 회의는 세 시입니다`
- `텍스트 입력: 파일 첨부 버튼 눌러줘`

접두어는 입력하지 않고 뒤의 내용만 입력합니다.

기본 `relaxed` 정책도 삭제·전송·공유·종료는 같은 대상에 대한 두 번째 `확인`을 요구합니다. 저장·적용 같은 일반 단일 동작은 후보가 명확하면 실행합니다. `파일 첨부`, `이 파일`, `열기 버튼`처럼 구조적으로 해석된 대상은 명령과 AX 역할이 일치해야 합니다. 요청 하나당 후보 하나만 실행하며 창, 접근성 identity, 활성 상태, 얼굴, 일시정지, 커서, 결과 시간을 계속 검사합니다. 임의 좌표·셸 명령·여러 대상 연속 실행은 지원하지 않습니다.

`strict` 정책은 기존 저위험 탐색·파일 allowlist와 명령/접근성 이름·역할 대조를 추가합니다. 제한이 너무 강하면 기본 `relaxed`를 사용하고, 오작동 방지가 더 중요하면 다음처럼 실행합니다.

```bash
python head_mouse.py --screen-assistant --screen-policy strict
```

개인정보 보호와 안전을 위해 다음 제한을 적용합니다.

- `--ax-intent-only`는 화면을 캡처하지 않습니다. 기본 하이브리드 모드는 두 AX 단계가 모두 실패한 경우에 커서 원형을 메모리 캡처하고, 필요할 때만 주 화면으로 넓힙니다. 임시 스크린샷 파일은 만들지 않습니다.
- 화면 이미지는 `localhost` 또는 loopback IP의 Ollama에만 전송할 수 있습니다. 외부 URL, 프록시, redirect는 거부합니다.
- AX 후보는 라벨·역할·지원 동작·거리로 먼저 순위를 정합니다. 커서 주변이나 현재 창 전체에서 정확히 찾으면 VLM을 호출하지 않습니다.
- AX로 정하지 못한 경우 OpenCV가 만든 번호 후보 중 하나만 모델이 선택합니다. 모델은 임의 좌표, 키보드 입력, 셸 명령 또는 여러 동작을 만들 수 없습니다.
- 화면 속 문구는 비신뢰 데이터로 취급하며, 음성 명령만 사용자 지시로 사용합니다.
- 모델에는 라벨 때문에 작은 아이콘이 가려지지 않도록 깨끗한 원본 ROI와 번호가 표시된 ROI를 함께 제공합니다.
- worker는 화면을 분석만 합니다. 메인 루프가 음성 시작 당시 커서 창과 실제 전면 창을 별도로 고정하고, 해당 단계의 Quartz 창·`CFEqual` AX identity·식별자·역할·이름·상태·주변 픽셀을 다시 확인합니다. AX 직접 동작은 커서를 강제로 이동하지 않습니다. 좌표 fallback만 대상 위치로 이동한 뒤 다시 확인합니다. 파일 열기는 첫 클릭 후 일시정지·얼굴·커서·결과 시간·창·파일 역할·AX identity를 다시 확인합니다.

실행 결과는 미리보기에 `완료`, `대상을 찾지 못함`, `실행 실패` 정도로만 표시됩니다. 내부 후보 점수·모델 응답·안전 상태 토큰은 일반 실행에 표시하지 않습니다.

hover 중 버튼의 색만 바뀌는 일반적인 효과는 허용하지만 글자·윤곽·접근성 상태가 바뀌면 클릭을 취소합니다. 애니메이션이 큰 컨트롤은 안전을 위해 정상 대상도 거부할 수 있으므로, 애니메이션이 끝난 뒤 커서를 더 가까이 두고 다시 명령하세요.

VLM이 필요한 첫 요청은 모델을 먼저 메모리에 올린 뒤 화면과 AX 후보를 새로 관찰합니다. 10분 유휴에 가까워지면 다시 예열하고 재관찰하므로 콜드 로딩 전의 오래된 화면을 실행하지 않습니다. 더 가벼운 비전 모델을 이미 설치했다면 다음처럼 바꿀 수 있지만, Ollama의 `vision` capability가 없는 모델은 실행 전에 거부됩니다.

```bash
python head_mouse.py --screen-assistant --screen-model gemma3:4b
```

현재 시각 fallback과 커서 좌표는 macOS 주 화면 기준입니다. 보조 모니터의 기준점은 거부합니다. 커서 우선 범위는 `--intent-radius 140`, 클릭 기준은 `--screen-confidence 0.90`처럼 조절할 수 있습니다. Ollama 입력 형식은 [Vision 문서](https://docs.ollama.com/capabilities/vision)와 [Structured Outputs 문서](https://docs.ollama.com/capabilities/structured-outputs)를 따릅니다.

### 진단 로그와 A/B/C 평가

프로젝트의 `logs/interactions.jsonl`에는 시각·음성 원본, 전체 AX 트리, 명령·대상 제목 원문, 내용 기반 digest를 저장하지 않습니다. 명령과 대상 제목은 길이만 남깁니다. 기본 경로는 실행 위치와 무관한 절대 경로로 고정되며 파일 권한은 `0600`, 로그 폴더는 `0700`입니다.

사용자 적응 프로필은 `~/Library/Application Support/HeadMouse/adaptive-profile-v1.json`에 원자적으로 저장됩니다. 검색 엔진별 성공 횟수, 크기가 제한된 고정 거리·움직임 histogram, 허용된 동작/입력 출처별 성공·실패 횟수만 포함하며 파일 권한은 `0600`, 폴더는 `0700`, 크기는 64KB로 제한됩니다.

명세의 동일 trial 비교 도구:

```bash
.venv/bin/python evaluate_intent_trials.py \
  docs/intent_trials.example.jsonl \
  --production-ranker \
  --format markdown
```

- A: 현재 커서 최근접
- B: 현재점 + 명령
- C: 명령 `0.55` + 궤적 `0.30` + 현재점 `0.15`
- 결과: 성공률, 평균/p95 지연, 오실행, 무선택, 지나침 복구, 재선택

실기 검증은 Finder, Safari/Chrome, 메모 또는 계산기 중 최소 3개 앱에서 `저장`, `공유`, `닫기`, `열기`, `선택`, `검색`, `뒤로`를 시험하고 trial JSONL의 `manual_verified`를 `true`로 기록합니다. 예제 데이터는 형식 설명용이며 실제 검증 결과로 간주하지 않습니다.

## 하드웨어 없는 테스트

테스트는 실제 카메라, Vision 요청, 전역 키 감시와 PyAutoGUI 마우스 동작을 호출하지 않습니다.

```bash
python -m compileall head_mouse.py computer_agent.py ollama_computer_agent.py agent_memory.py adaptive_profile.py macos_computer.py screen_assistant.py screen_overlay.py trajectory_assistant.py evaluate_intent_trials.py tests
python -m unittest discover -s tests -v
python head_mouse.py --help
```

단위 테스트와 `AGENT_DRY_RUN=1`은 실제 API 화면 관찰·macOS 입력·결과 재관찰을 증명하지 않습니다. 실제 검증은 [컴퓨터 에이전트 수동 테스트](docs/computer_agent_manual_test.md)의 체크리스트를 사용합니다.

## iPhone 카메라를 사용하지 않는 이유

일반적인 OpenCV `VideoCapture(0)`은 macOS 장치 우선순위에 따라 iPhone 연속성 카메라를 열 수 있습니다. 이 프로그램은 AVFoundation에서 `AVCaptureDeviceTypeBuiltInWideAngleCamera` 장치만 선택하며, 내장 카메라가 없으면 다른 카메라로 대체하지 않습니다.

시스템 전체에서 연속성 카메라를 끄려면 iPhone의 `설정 → 일반 → AirPlay 및 연속성 → 연속성 카메라`를 끌 수 있습니다.
